# 5. Moving and handling objects

How motions run:
- `goto` moves the grasp point in a straight Cartesian line when kinematically feasible
  (`path='line'` and `path='auto'` both request it). Near objects or the
  table, prefer straight lines and move horizontally at a safe clearance height before descending.
- Check the Move receipt before continuing. X1 offers no dry-run IK or alternative poses.
  If the pose was not reached, inspect the measured pose before choosing another approach.
- Only one arm moves at a time; the other holds its pose, and a closed gripper keeps squeezing.
- Check `.ok`, `.reached`, `.blocked`, and `.at` after moves. For intentional contact (pressing,
  pushing, or inserting), pass `contact=True` and verify the resulting pose and visual outcome.

The gripper:
- `opening` in `0..1` controls the normalized X1 gripper position (0 = fully closed, 1 = fully open).
- It is position-controlled: `'close'` squeezes whatever sits between the pads and maintains grip
  while moving.
- After closing, check `g.holding` and `g.opening` alongside a visual check: `holding=True` with a
  plausible opening indicates a grasp; fully closed indicates a miss except on very thin deformable
  items (cloth, paper), which should be confirmed visually from the wrist camera.

General manipulation principles:
- **Picking from above**: move to a clearance height above the object with the gripper open and
  `yaw` aligned across its graspable dimension, verify alignment with the wrist camera if needed,
  descend straight down to the grasp height while keeping fingertips clear of the table, close the
  gripper, check `g.holding`, lift straight up, and verify visually that the object lifted.
- **Side and angled grasps**: tall or narrow standing objects are often steadier when approached
  horizontally or at a moderate pitch near mid-to-upper height, keeping the approach clear of
  neighboring objects.
- **Long or asymmetric objects**: grip across the narrow width near the balance point so the object
  does not pivot or slip.
- **Hollow objects (cups, bowls, containers)**: when grasping by a rim or handle, the grasp point
  `(gx, gy)` is offset from the object center `(cx, cy)` by `dx = gx - cx, dy = gy - cy`. Account
  for that offset when placing the object center over a target `(tx, ty)` by aiming the grasp point
  at `(tx + dx, ty + dy)`.
- **Putting down and stacking**: lift high enough to clear obstacles plus any part of the object
  hanging below the grasp point, move horizontally at clearance height, descend straight down until
  supported just above the target surface, open the gripper, and lift straight up before moving
  sideways.
- **Insertions**: align the object's axis with the opening before the final straight descent and
  lower into the opening before releasing.
- **Pushing and pressing**: close the gripper, approach carefully, move in straight segments with
  `contact=True`, and verify visually after each step.
- **Pouring**: align the container opening over the target, tilt smoothly in stages using `roll`
  or `pitch`, wait (`robot.wait`) for transfer to complete, then return upright before placing the
  container down.
- **Dynamic scenes / turn-taking**: use `robot.wait(n)` and `robot.look(...)` to observe moving
  elements or wait for another arm to finish its turn when required by the task description.

Coordinating two arms:
- Each arm reaches its own side best. Before grasping, consider whether the intended
  placement pose is reachable with the same arm to avoid unnecessary hand-overs.
- When both arms are needed, keep the idle arm raised and clear of the active arm's trajectory and
  the head camera view.
- For a precision pick, end the approach cell with the open gripper above the source and
  `robot.look(arm + '_wrist', grid=True)`. Inspect this picture in the next turn before descending.
  Compare the target to the closing line between the pads. The wrist image center may be offset.
  End the grasp cell by printing the Grip and showing a wrist picture before moving away.
