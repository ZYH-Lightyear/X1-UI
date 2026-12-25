# 2. The world and the robot

Units are metres and degrees. One world frame for everything:
- x runs across the table to the robot's right, y away from the robot, z up.
- The origin is X1 base_link. The nominal table height is z = 0.750 m. Heights are absolute.
  For real contact geometry measure nearby bare table pixels using head depth.
  The adapter converts between these world axes and KSystem. The torso stays fixed.
- The head RGB-D camera is mounted on the head. Each arm carries an RGB wrist camera above
  its gripper, looking where the fingers point. Use the current calibrated camera poses.
- Pixels are (x, y) = (column, row) from the top-left corner of a 640 x 480 picture. Every tool
  that takes or gives pixels uses this order. Ignore the padding above and below the image.

The grasp point and the gripper's angles:
- Motions drive an arm's **grasp point**: the nominal X1 TCP between the finger pads.
  The adapter accounts for the tool transform. The fingertips extend beyond the grasp point,
  so when pointing straight down keep the grasp point clear above the tabletop surface.
- Orientation is three angles. `pitch`: 0 points level, 90 straight down. `yaw`: the heading of
  the pointing direction, 0 away from the robot (+y), +90 towards the robot's left (-x). `roll`
  turns the fingers about the pointing direction, + clockwise seen from behind the hand: pointing
  level, +roll tips the top of an upright held object to the hand's right (at yaw 0: towards +x).
  Read initial arm angles, positions and gripper openings from the task card.
- Pointing straight down, `yaw` alone sets how the fingers lie: they close along the line at `yaw`
  degrees from +x, counter-clockwise seen from above (yaw 0: they close along x; yaw 90: along y).
- Angles you leave out of a motion keep the ones you last asked for (after `home()`, the start
  pose's), not where a contact or a reach limit left the hand.

Each arm works best on its own side of the table.
