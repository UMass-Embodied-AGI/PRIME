# RoboDojo on Isaac Sim 6.1

Apply the three numbered patches in order to RoboDojo at `c3af1ac` with
`git am` as shown in the [installation guide](../../../README.md).
Use a clean checkout. The patches retain the OpenHands authorship and
co-authorship recorded in the original commits.

1. Adapt simulator initialization, camera buffers and pose conventions to
   Isaac Lab 3 while retaining the external WXYZ convention.
2. Restore the Lab 2 rendering presets for camera observations.
3. Use the Lab 3 Kit visualizer to select compatible extensions at startup.

Use a fresh environment for the `lab` step. To resume a completed environment
build, specify only the remaining steps in `STEPS`, for example
`STEPS="curobo link"`. The link step accepts existing links to the same files
and stops on conflicts. The freeze file records the reference installation.
