## Brick Forge helpers (optional)
`brickforge.outils_ba` adds a stud/plate grid and a live viewer. Use them only where they help; `attach` stays the safest join.
```python
from brickforge.outils_ba import poser, pose_grille, verifier
poser(A, "3001", x=0, z=-1, k=0, couleur="white")        # footprint centre at (x, z) studs, bottom k plates above the table
poser(A, "3023", x=0.5, z=-1, k=3, couleur="red", rot=90)  # rot: degrees about the vertical; a brick is 3 plates
A.add("3005", pose=pose_grille("3005", 1.5, -0.5, 3), color="red")  # same grid, as a Pose
verifier(A, "{{ nom }}")  # check(A), then shows the model live in the Brick Forge Lab, faulty parts in red
```
Front faces the viewer (-z), right is +x. The footprint ignores side studs and clips (87087, 11211…): no manual offset.
Use `verifier(model, "{{ nom }}")` instead of `check(model)` every time you check; it is allowed to write
`creations/{{ nom }}.json`, the Lab's sandbox file.
Passing the check is not the end: render, compare with what a published set would show, and refine.
