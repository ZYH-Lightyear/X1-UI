# 4. Seeing and measuring

The head camera provides registered depth when indicated on the task card. The wrist cameras
provide RGB only. All views have calibrated camera models.

A good order of work:
1. **Look.** `robot.look('all', tile=True)` puts the three cameras side by side in one picture.
   `robot.look('head', grid=True)` draws a pixel coordinate grid. To inspect fine details or read a
   pixel accurately, enlarge the region around it:
   `robot.look('head', crop=(x0, y0, x1, y1), zoom=3)`. Labels on an enlarged crop remain in
   full-picture pixel coordinates.
2. **Find & inspect.** `robot.find('head', ...)` returns candidate masks from local pure-RGB
   segmentation, or you can analyze `robot.image(cam)` directly with numpy and cv2. Check outlines
   with `robot.look('head', masks=[m1, m2])` before acting on them.
3. **Measure the source and destination independently.**
   - For color targets use RGB pixel values from `im = robot.image('head')` at `im[v, u]`.
     Locate the center of each top face, away from sides, shadows and silhouettes.
   - On X1 with registered head depth, use this first for each top face and nearby bare table:
     ```python
     def surface(u, v):
         pts = [robot.to_world('head', (u+i, v+j)).xyz
                for i,j in [(0,0),(-2,0),(2,0),(0,-2),(0,2)]]
         good = [p for p in pts if p is not None]
         return np.median(good, axis=0) if good else None
     ```
     Keep samples on the same surface. If depth is missing, select another interior pixel.
     Supplying `z=` bypasses depth. Never substitute an assumed object height for a measurement.
     The measured top is a surface, not the grasp center. Estimate the grasp height between
     the local support and the top, allowing for the fingers extending as the jaws close.
   - With head depth, `robot.to_world('head', (x, y))` reads the visible surface at the pixel.
     Use `.xyz` for its world coordinates.
   - `robot.to_world(cam, (x, y), z=height)` intersects the camera ray through pixel `(x, y)` with
     the horizontal plane `z = height`. Use only for an independently measured plane.
   - `robot.to_world(cam1, (x1, y1), pair=(cam2, (x2, y2)))` triangulates the same 3-D point seen
     in two calibrated cameras and reports the ray-to-ray residual.
   - `robot.measure(target)` uses registered depth for a head mask when available, or combines
     calibrated RGB views into a 3-D bounding estimate. Single-view RGB height is inherently
     ambiguous along the camera ray; add a second viewpoint with a wrist
     camera positioned above and looking at the object when higher 3-D precision is needed.
4. **Check before committing** a motion near objects: overlay the projected target on the image
   with `robot.look('head', marks=[('world', xyz, 'target')])` or check `robot.to_pixel(xyz, cam)`.

Good to know:
- Everything reads the CURRENT pictures. After an arm or object moves, re-observe from current
  frames rather than trusting stale positions.
- An arm positioned directly above an object can occlude it from the head camera; move the arm
  clear before inspecting that region from `head`.
- A held object or partially occluded object measures unreliably; track where a held object sits
  relative to the gripper and verify with wrist/head pictures.
- `robot.image(cam)` gives the raw RGB numpy array `(480, 640, 3)` for direct visual analysis with
  numpy and cv2.
