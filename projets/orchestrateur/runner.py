"""Moteur complet de l'orchestrateur LEGO multi-agents (Architecte -> Sous-agents -> Agrégation -> Juge -> Finitions).

Rôle :
- Piloter les 5 phases du pipeline avec observabilité totale et mode strict permanent :
  0. Architecte (plan JSON structuré + validation DAG + réparation automatique si besoin)
  1..K. Sous-agents bâtisseurs sans historique, exécutés vague par vague (parallèle ou séquentiel)
  K+1. Agrégation vérifiée par buildcheck avec résolution automatique des conflits d'interface
  K+2. Juge amnésique (reconnaissance à l'aveugle + critique proportions/beauté)
  K+3. Agent de finitions + re-jugement + garde-fou anti-régression + export LDraw + rapport HTML

Commande :
    python -m orchestrateur "un chef cuisinier style BrickHeadz" --name exp-chef --provider anthropic
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from atelier import tools as T
from atelier.model import BASE as ATELIER_BASE, Model
from orchestrateur.llm import LLMClient, Message, ToolResult, extract_json
from orchestrateur.merge import clone_model, merge_wave
from orchestrateur.prompts import (
    ARCHITECT_SYSTEM,
    FINISHER_SYSTEM,
    JUDGE_BLIND_SYSTEM,
    JUDGE_CRITIQUE_SYSTEM,
    MEMBER_BUILDER_SYSTEM,
    architect_repair_prompt,
    architect_user_prompt,
    finisher_user_prompt,
    judge_critique_user_prompt,
    member_builder_brief,
)
from orchestrateur.schema import ArchitecturePlan, MemberSpec
from orchestrateur.strict_atelier import (
    _ATELIER_LOCK,
    BoxConstraint,
    StrictAtelierSession,
    tool_declarations,
)
from orchestrateur.trace import RunTrace


def _safe_model_name(name: str, max_len: int = 58) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", name.lower().strip()).strip("-_")
    if not s or not s[0].isalnum():
        s = "m-" + s
    return s[:max_len]


@dataclass
class OrchestratorConfig:
    subject: str
    run_name: str
    provider: str = "anthropic"
    model: str | None = None
    architect_model: str | None = None
    judge_model: str | None = None
    finisher_model: str | None = None
    ref_image: str | None = None
    extra_constraints: str = ""
    parallel_waves: bool = True
    max_turns_member: int = 18
    max_turns_finisher: int = 12
    dry_run_plan: bool = False
    skip_finisher: bool = False
    skip_judge: bool = False
    keep_last_images: int = 2
    verbose: bool = True


class BrickOrchestrator:
    """Orchestrateur complet reliant un ou plusieurs LLM à l'Atelier Brick Forge strict."""

    def __init__(
        self,
        cfg: OrchestratorConfig,
        llm_builder: LLMClient | None = None,
        llm_architect: LLMClient | None = None,
        llm_judge: LLMClient | None = None,
        llm_finisher: LLMClient | None = None,
    ):
        self.cfg = cfg
        self.cfg.run_name = _safe_model_name(cfg.run_name, max_len=40)
        self.llm_builder = llm_builder or LLMClient(provider=cfg.provider, model=cfg.model)
        self.llm_architect = llm_architect or (
            LLMClient(provider=cfg.provider, model=cfg.architect_model) if cfg.architect_model else self.llm_builder
        )
        self.llm_judge = llm_judge or (
            LLMClient(provider=cfg.provider, model=cfg.judge_model) if cfg.judge_model else self.llm_builder
        )
        self.llm_finisher = llm_finisher or (
            LLMClient(provider=cfg.provider, model=cfg.finisher_model) if cfg.finisher_model else self.llm_builder
        )

        self.trace_dir = ATELIER_BASE / self.cfg.run_name / "trace"
        self.trace = RunTrace(
            trace_dir=self.trace_dir,
            run_name=self.cfg.run_name,
            subject=cfg.subject,
            provider=self.llm_builder.provider,
            model=self.llm_builder.model,
        )

    def _log(self, msg: str) -> None:
        if self.cfg.verbose:
            print(msg, flush=True)

    # ------------------------------------------------------------------ Boucle générique d'un agent outillé

    def _run_tool_agent(
        self,
        phase_name: str,
        llm: LLMClient,
        system_prompt: str,
        initial_user_msg: Message,
        session: StrictAtelierSession,
        role: str,
        max_turns: int,
    ) -> int:
        """Exécute la boucle conversationnelle d'un agent (sans historique préalable) jusqu'à `done` ou `max_turns`."""
        tools = tool_declarations(role=role)
        messages: list[Message] = [initial_user_msg]
        turns = 0

        for turn in range(1, max_turns + 1):
            turns = turn
            resp = llm.chat(
                system=system_prompt,
                messages=messages,
                tools=tools,
                keep_last_images=self.cfg.keep_last_images,
            )
            self.trace.add_usage(resp.input_tokens, resp.output_tokens)
            self.trace.log_event(
                phase_name,
                "llm_turn",
                {
                    "turn": turn,
                    "text": resp.text[:400],
                    "tool_calls": [tc.name for tc in resp.tool_calls],
                    "tokens_in": resp.input_tokens,
                    "tokens_out": resp.output_tokens,
                    "latency_s": resp.latency_s,
                },
            )
            messages.append(Message(role="assistant", text=resp.text, tool_calls=resp.tool_calls))

            if not resp.tool_calls:
                # L'agent a répondu en texte sans appeler `done` : on lui demande de conclure proprement
                if session.done_summary is not None:
                    break
                messages.append(
                    Message(
                        role="user",
                        text=(
                            "Si tu as terminé ta construction, vérifie avec `render` puis appelle impérativement "
                            "l'outil `done(resume=..., points_sortie_libres=...)`."
                        ),
                    )
                )
                continue

            results: list[ToolResult] = []
            for tc in resp.tool_calls:
                res_dict, res_imgs = session.execute(tc.name, tc.args)
                self.trace.log_event(
                    phase_name,
                    "tool_call",
                    {
                        "turn": turn,
                        "tool": tc.name,
                        "args": tc.args,
                        "ok": res_dict.get("ok", True),
                        "cause": res_dict.get("cause"),
                        "erreur": res_dict.get("erreur"),
                    },
                )
                results.append(
                    ToolResult(
                        call_id=tc.id,
                        name=tc.name,
                        content=json.dumps(res_dict, ensure_ascii=False, default=str),
                        images=res_imgs,
                    )
                )

            messages.append(Message(role="tool", tool_results=results))
            if session.done_summary is not None:
                break

            # Avertissement à l'avant-dernier tour pour forcer la finalisation propre
            if turn == max_turns - 1:
                messages.append(
                    Message(
                        role="user",
                        text="Dernier tour disponible : fais un rendu rapide si nécessaire et appelle `done` maintenant.",
                    )
                )

        return turns

    # ------------------------------------------------------------------ Phase 0 : Architecte

    def _run_architect(self) -> tuple[ArchitecturePlan, list[list[MemberSpec]]]:
        self._log(f"[Phase 0] Architecte — conception globale de « {self.cfg.subject} »...")
        imgs = [self.cfg.ref_image] if self.cfg.ref_image else []
        messages = [
            Message(
                role="user",
                text=architect_user_prompt(self.cfg.subject, bool(imgs), self.cfg.extra_constraints),
                images=imgs,
            )
        ]

        plan: ArchitecturePlan | None = None
        waves: list[list[MemberSpec]] = []
        warnings: list[str] = []

        for attempt in range(2):
            resp = self.llm_architect.chat(
                system=ARCHITECT_SYSTEM,
                messages=messages,
                tools=None,
                json_mode=True,
                keep_last_images=2,
            )
            self.trace.add_usage(resp.input_tokens, resp.output_tokens)
            self.trace.log_event(
                "architect",
                "plan_attempt",
                {"attempt": attempt + 1, "tokens_in": resp.input_tokens, "tokens_out": resp.output_tokens},
            )
            messages.append(Message(role="assistant", text=resp.text))

            try:
                raw = extract_json(resp.text)
                plan = ArchitecturePlan.from_dict(raw, sujet_fallback=self.cfg.subject)
                waves, warnings = plan.validate_and_waves()
            except Exception as e:
                if attempt == 0:
                    self._log(f"  -> Plan invalide ({e}), passe de réparation...")
                    messages.append(Message(role="user", text=architect_repair_prompt([], error=str(e))))
                    continue
                raise

            # Si des boîtes de la même vague se chevauchent fortement, on tente une réparation au 1er essai
            overlap_warns = [w for w in warnings if "chevauchement" in w]
            if overlap_warns and attempt == 0:
                self._log(f"  -> {len(overlap_warns)} chevauchement(s) détecté(s), affinement du plan...")
                messages.append(Message(role="user", text=architect_repair_prompt(overlap_warns)))
                continue
            break

        assert plan is not None
        self.trace.plan = plan.to_dict()
        self.trace.plan_warnings = warnings
        self.trace.waves_meta = [[m.id for m in w] for w in waves]
        self.trace.save_json("plan.json", self.trace.plan)
        self._log(
            f"  -> Plan validé : {len(plan.membres)} membres en {len(waves)} vague(s) : "
            + " -> ".join(str([m.id for m in w]) for w in waves)
        )
        return plan, waves

    # ------------------------------------------------------------------ Phase 1..K : Un sous-agent membre

    def _build_one_member(
        self,
        plan: ArchitecturePlan,
        member: MemberSpec,
        wave_idx: int,
        siblings: list[MemberSpec],
        handovers_by_id: dict[str, dict[str, Any]],
        replayed_sequential: bool = False,
    ) -> tuple[str, str, set[str], dict[str, Any]]:
        """Lance un sous-agent isolé (sans historique) pour construire un membre sur un fork du modèle."""
        suffix = f"w{wave_idx}_{member.id}" + ("_seq" if replayed_sequential else "")
        fork_name = _safe_model_name(f"{self.cfg.run_name}__{suffix}")
        parent_ids = clone_model(self.cfg.run_name, fork_name)

        forbidden = [
            {"member": s.id, "box": s.boite}
            for s in siblings
            if s.id != member.id and not replayed_sequential
        ]
        box_constraint = BoxConstraint.from_dict(member.boite, forbidden=forbidden)
        session = StrictAtelierSession(
            model_name=fork_name,
            default_group=member.id,
            box_constraint=box_constraint,
            protected_ids=parent_ids,
        )

        # Proprioception initiale + snaps parent disponibles + rendu parent
        with _ATELIER_LOCK:
            cx = (member.boite["x"][0] + member.boite["x"][1]) / 2
            cz = (member.boite["z"][0] + member.boite["z"][1]) / 2
            ck = member.boite["k"][0]
            snaps_near = T.free_snaps(
                accessible=True,
                at={"x": cx, "z": cz, "k": ck},
                radius=4.5,
                limit=35,
                model=fork_name,
            ).get("points", [])
            if not snaps_near:
                snaps_near = T.free_snaps(accessible=True, limit=35, model=fork_name).get("points", [])
            parent_render = T.render(
                views=["face", "droite", "dessus", "3/4"],
                labels=True,
                size=360,
                model=fork_name,
            ).get("image")
            smap_face = session.spatial_map("face")["carte"]
            smap_top = session.spatial_map("dessus")["carte"]

        parent_handovers = [
            {"id": dep, **handovers_by_id[dep]} for dep in member.depends_on if dep in handovers_by_id
        ]
        brief = member_builder_brief(
            plan=plan,
            member=member,
            parent_snaps=snaps_near,
            spatial_maps={"face": smap_face, "dessus": smap_top},
            forbidden_siblings=forbidden,
            parent_handovers=parent_handovers,
            has_ref_image=bool(self.cfg.ref_image),
        )

        init_imgs = []
        if self.cfg.ref_image:
            init_imgs.append(self.cfg.ref_image)
        if parent_render:
            init_imgs.append(parent_render)

        self._log(
            f"  [Vague {wave_idx} | Sous-agent « {member.id} »"
            + (" (rejeu séquentiel)" if replayed_sequential else "")
            + "] lancement sans historique..."
        )

        turns = self._run_tool_agent(
            phase_name=f"member:{member.id}",
            llm=self.llm_builder,
            system_prompt=MEMBER_BUILDER_SYSTEM,
            initial_user_msg=Message(role="user", text=brief, images=init_imgs),
            session=session,
            role="member",
            max_turns=self.cfg.max_turns_member,
        )

        # Captures visuelles de ce que ce sous-agent a produit (isolé + en contexte)
        with _ATELIER_LOCK:
            m_fork = Model(fork_name)
            added_ids = [p["id"] for p in m_fork.parts if p["id"] not in parent_ids]
            iso_rel = None
            ctx_rel = None
            if added_ids:
                iso_img = T.render(
                    views=["face", "droite", "dos", "3/4"],
                    only={"ids": ",".join(added_ids)},
                    labels=False,
                    size=340,
                    model=fork_name,
                ).get("image")
                ctx_img = T.render(
                    views=["face", "droite", "dos", "3/4"],
                    highlight={"ids": ",".join(added_ids)},
                    labels=False,
                    size=340,
                    model=fork_name,
                ).get("image")
                tag = f"w{wave_idx}_{member.id}" + ("_seq" if replayed_sequential else "")
                iso_rel = self.trace.copy_image(iso_img, f"member_{tag}_isolated")
                ctx_rel = self.trace.copy_image(ctx_img, f"member_{tag}_context")

        record = {
            "wave": wave_idx,
            "id": member.id,
            "nom": member.nom,
            "fork": fork_name,
            "replayed_sequential": replayed_sequential,
            "turns": turns,
            "added_parts": len(added_ids),
            "stats": dict(session.stats),
            "done_summary": session.done_summary or {"resume": "(limite de tours atteinte)", "points_sortie_libres": []},
            "render_isolated": iso_rel,
            "render_context": ctx_rel,
            "brief": brief,
        }
        self._log(
            f"  [Vague {wave_idx} | Sous-agent « {member.id} »] terminé : "
            f"+{len(added_ids)} pièces, {turns} tours, {session.stats['mutations_rejected']} rejets stricts."
        )
        return member.id, fork_name, parent_ids, record

    # ------------------------------------------------------------------ Juge Amnésique

    def _run_judge(self, tag: str, render_path: str, plan: ArchitecturePlan) -> dict[str, Any]:
        """Passe le modèle au Juge Amnésique (1. test aveugle sans sujet, 2. critique DA avec sujet)."""
        self._log(f"[Juge amnésique — {tag}] évaluation à l'aveugle + critique proportions/beauté...")

        # 1. Test de reconnaissance à l'AVEUGLE TOTAL (aucun contexte, aucun nom de sujet)
        blind_resp = self.llm_judge.chat(
            system=JUDGE_BLIND_SYSTEM,
            messages=[
                Message(
                    role="user",
                    text="Voici les vues (face, droite, dos, 3/4) d'une construction LEGO. Que représente-t-elle ?",
                    images=[render_path],
                )
            ],
            tools=None,
            json_mode=True,
        )
        self.trace.add_usage(blind_resp.input_tokens, blind_resp.output_tokens)
        try:
            blind = extract_json(blind_resp.text)
        except Exception:
            blind = {"hypotheses": [], "commentaire_general": blind_resp.text[:400]}

        # 2. Critique chirurgicale (avec sujet révélé + résultat du test aveugle)
        with _ATELIER_LOCK:
            summary = T.model_summary(model=self.cfg.run_name)
        crit_imgs = [render_path] + ([self.cfg.ref_image] if self.cfg.ref_image else [])
        crit_resp = self.llm_judge.chat(
            system=JUDGE_CRITIQUE_SYSTEM,
            messages=[
                Message(
                    role="user",
                    text=judge_critique_user_prompt(self.cfg.subject, plan, blind, summary),
                    images=crit_imgs,
                )
            ],
            tools=None,
            json_mode=True,
        )
        self.trace.add_usage(crit_resp.input_tokens, crit_resp.output_tokens)
        try:
            critique = extract_json(crit_resp.text)
        except Exception:
            critique = {"score_global_sur_100": 50, "defauts_prioritaires": [], "brut": crit_resp.text[:400]}

        out = {"tag": tag, "blind": blind, "critique": critique}
        self.trace.save_json(f"judge_{tag}.json", out)
        top_hyp = (blind.get("hypotheses") or [{}])[0]
        self._log(
            f"  -> Aveugle : « {top_hyp.get('sujet', '?')} » ({top_hyp.get('confiance_pct', '?')} %) | "
            f"Score global : {critique.get('score_global_sur_100', '?')}/100"
        )
        return out

    # ------------------------------------------------------------------ Agent de Finitions

    def _run_finisher(
        self,
        plan: ArchitecturePlan,
        judge_before: dict[str, Any],
        merge_notes: list[str],
    ) -> dict[str, Any]:
        self._log("[Phase Finitions] lancement de l'Agent de Finitions sur le modèle agrégé...")
        with _ATELIER_LOCK:
            summary = T.model_summary(model=self.cfg.run_name)
            labeled_render = T.render(
                views=["face", "droite", "dos", "3/4"],
                labels=True,
                size=420,
                model=self.cfg.run_name,
            ).get("image")

        session = StrictAtelierSession(
            model_name=self.cfg.run_name,
            default_group="finitions",
            box_constraint=None,
            protected_ids=None,
        )
        prompt = finisher_user_prompt(
            plan=plan,
            critique=judge_before.get("critique") or {},
            blind=judge_before.get("blind") or {},
            summary=summary,
            merge_notes=merge_notes,
        )
        init_imgs = []
        if self.cfg.ref_image:
            init_imgs.append(self.cfg.ref_image)
        if labeled_render:
            init_imgs.append(labeled_render)

        turns = self._run_tool_agent(
            phase_name="finisher",
            llm=self.llm_finisher,
            system_prompt=FINISHER_SYSTEM,
            initial_user_msg=Message(role="user", text=prompt, images=init_imgs),
            session=session,
            role="finisher",
            max_turns=self.cfg.max_turns_finisher,
        )
        self._log(
            f"  -> Finitions terminées : {turns} tours, "
            f"{session.stats['mutations_ok']} modifs OK, {session.stats['mutations_rejected']} rejets stricts."
        )
        return {
            "turns": turns,
            "stats": dict(session.stats),
            "done_summary": session.done_summary or {"resume": "(limite de tours atteinte)"},
        }

    # ------------------------------------------------------------------ Pipeline principal

    def run(self) -> dict[str, Any]:
        """Exécute tout le pipeline et garantit la génération du rapport HTML final."""
        try:
            if self.cfg.ref_image:
                self.trace.ref_image = self.trace.copy_image(self.cfg.ref_image, "reference")

            # Phase 0 : Architecte
            plan, waves = self._run_architect()
            if self.cfg.dry_run_plan:
                report_path = self.trace.write_html_report()
                return {"status": "plan_only", "plan": plan.to_dict(), "rapport": str(report_path)}

            # Création du modèle principal avec son socle
            with _ATELIER_LOCK:
                T.model_new(
                    name=self.cfg.run_name,
                    base_part=plan.base_part,
                    base_color=plan.base_color,
                    overwrite=True,
                )
                if self.cfg.ref_image:
                    T.image_load(self.cfg.ref_image, name="ref", kind="inspiration", model=self.cfg.run_name)
                T.model_mark("socle initial", model=self.cfg.run_name)

            # Phases 1..K : Vagues de sous-agents isolés + Agrégation par vague
            handovers: dict[str, dict[str, Any]] = {}
            all_merge_notes: list[str] = []

            for wi, wave in enumerate(waves, start=1):
                self._log(f"[Vague {wi}/{len(waves)}] membres : {[m.id for m in wave]}")
                wave_forks: list[tuple[str, str, set[str]]] = []
                wave_records: dict[str, dict[str, Any]] = {}

                if self.cfg.parallel_waves and len(wave) > 1:
                    with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                        futs = {
                            pool.submit(self._build_one_member, plan, m, wi, wave, handovers, False): m
                            for m in wave
                        }
                        for fut in as_completed(futs):
                            mid, fname, pids, rec = fut.result()
                            wave_records[mid] = rec
                            wave_forks.append((mid, fname, pids))
                    # Réordonne selon l'ordre du plan pour une agrégation déterministe
                    order = {m.id: i for i, m in enumerate(wave)}
                    wave_forks.sort(key=lambda x: order[x[0]])
                    for m in wave:
                        self.trace.members.append(wave_records[m.id])
                        handovers[m.id] = wave_records[m.id]["done_summary"]
                else:
                    for m in wave:
                        mid, fname, pids, rec = self._build_one_member(plan, m, wi, wave, handovers, False)
                        self.trace.members.append(rec)
                        handovers[mid] = rec["done_summary"]
                        wave_forks.append((mid, fname, pids))

                # Agrégation de la vague dans le modèle principal
                mg = merge_wave(self.cfg.run_name, wave_forks)
                all_merge_notes.extend(mg.notes)

                # Résolution automatique des éventuels conflits d'interface (rejeu séquentiel sur base déjà fusionnée)
                if mg.conflicting_members:
                    self._log(f"  -> Résolution de conflit sur {mg.conflicting_members} en mode séquentiel...")
                    for cmid in mg.conflicting_members:
                        cm = plan.member_by_id(cmid)
                        mid2, fname2, pids2, rec2 = self._build_one_member(
                            plan, cm, wi, wave, handovers, replayed_sequential=True
                        )
                        self.trace.members.append(rec2)
                        handovers[mid2] = rec2["done_summary"]
                        mg2 = merge_wave(self.cfg.run_name, [(mid2, fname2, pids2)])
                        all_merge_notes.extend(mg2.notes)
                        mg.notes.extend(mg2.notes)
                        mg.added_parts += mg2.added_parts

                self.trace.merges.append({
                    "wave": wi,
                    "ok": not mg.conflicting_members,
                    "added_parts": mg.added_parts,
                    "notes": mg.notes,
                })
                with _ATELIER_LOCK:
                    T.model_mark(f"apres vague {wi}", model=self.cfg.run_name)

            # Phase Agrégation : contrôle complet + rendu neutre 4 vues
            with _ATELIER_LOCK:
                agg_check = T.check(model=self.cfg.run_name)
                T.model_mark("modele agrege", model=self.cfg.run_name)
                v_agg = Model(self.cfg.run_name).version
                agg_img = T.render(
                    views=["face", "droite", "dos", "3/4"],
                    labels=False,
                    size=420,
                    model=self.cfg.run_name,
                ).get("image")

            self.trace.aggregate_check = agg_check
            self.trace.aggregate_render = self.trace.copy_image(agg_img, "aggregate")
            self._log(f"[Agrégation] {agg_check['résumé']} ({agg_check['pièces']} pièces)")

            # Phase Juge (avant finitions)
            judge_before: dict[str, Any] = {}
            if not self.cfg.skip_judge and agg_img:
                judge_before = self._run_judge("before", agg_img, plan)
                self.trace.judge_before = judge_before

            # Phase Finitions + Anti-régression
            if not self.cfg.skip_finisher:
                self.trace.finisher = self._run_finisher(plan, judge_before, all_merge_notes)
                with _ATELIER_LOCK:
                    fin_check = T.check(model=self.cfg.run_name)
                    fin_img = T.render(
                        views=["face", "droite", "dos", "3/4"],
                        labels=False,
                        size=420,
                        model=self.cfg.run_name,
                    ).get("image")

                if not self.cfg.skip_judge and fin_img:
                    judge_after = self._run_judge("after", fin_img, plan)
                    self.trace.judge_after = judge_after
                    sb = float((judge_before.get("critique") or {}).get("score_global_sur_100", 50))
                    sa = float((judge_after.get("critique") or {}).get("score_global_sur_100", 50))
                    if sa < sb - 3.0:
                        self._log(f"[Anti-régression] score {sa:.0f} < {sb:.0f} -> rollback vers v{v_agg} (agrégé).")
                        with _ATELIER_LOCK:
                            T.model_goto(v_agg, model=self.cfg.run_name)
                            T.model_mark("final (rollback anti-regression)", model=self.cfg.run_name)
                            fin_check = T.check(model=self.cfg.run_name)
                            fin_img = agg_img
                        self.trace.anti_regression = {
                            "kept": "before",
                            "score_before": sb,
                            "score_after": sa,
                            "decision": f"rollback vers agrégé ({sb:.0f} > {sa:.0f})",
                        }
                    else:
                        with _ATELIER_LOCK:
                            T.model_mark("final apres finitions", model=self.cfg.run_name)
                        self.trace.anti_regression = {
                            "kept": "after",
                            "score_before": sb,
                            "score_after": sa,
                            "decision": f"finitions conservées ({sb:.0f} -> {sa:.0f})",
                        }
                else:
                    with _ATELIER_LOCK:
                        T.model_mark("final apres finitions", model=self.cfg.run_name)

                self.trace.final_check = fin_check
                self.trace.final_render = self.trace.copy_image(fin_img, "final")
            else:
                self.trace.final_check = agg_check
                self.trace.final_render = self.trace.aggregate_render

            with _ATELIER_LOCK:
                export_res = T.model_export("ldr", model=self.cfg.run_name)

            report_path = self.trace.write_html_report()
            self._log(f"[Terminé] Export LDraw : {export_res['fichier']}")
            self._log(f"[Terminé] Rapport visuel : {report_path}")
            return {
                "status": "ok",
                "model": self.cfg.run_name,
                "export_ldr": export_res["fichier"],
                "rapport": str(report_path),
                "check": self.trace.final_check,
            }
        finally:
            # Toujours écrire le rapport même si une étape lève une exception
            try:
                self.trace.write_html_report()
            except Exception:
                pass
