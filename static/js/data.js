window.RT = {
  families: [
   {
    "k": "Sorting",
    "task": "A33",
    "success": {"pass": ["Every object is inside the container assigned to its kind.", "No part of any object is inside the other container.", "All objects are let go and still."], "fail": []},
    "w": [
     [
      "sorting_panda",
      "Franka Panda",
      "Bedroom",
      6626,
      "Put every milk carton in the wooden tray and every film cartridge in the blue pouring jug."
     ],
     [
      "sorting_xarm7",
      "xArm7",
      "Kitchen",
      2415,
      "Put every black chess pawn in the black frying pan and every brown pear in the wooden sand tray."
     ],
     [
      "sorting_ur5e",
      "UR5e",
      "Living room",
      7140,
      "Put every checker in the white strainer jug and every chamfered block in the white square plate."
     ]
    ]
   },
   {
    "k": "Open and store",
    "task": "L43",
    "success": {"pass": ["The object is inside, with its whole body within the interior walls, resting on the interior floor.", "The object is let go and still."], "fail": ["The door opens more than halfway before the object is picked up.", "The object is let go before it is inside."]},
    "w": [
     [
      "open_and_store_ur5e",
      "UR5e",
      "Kitchen",
      1781,
      "Pick up the wooden ball, open the fridge door without putting the wooden ball down, then put the wooden ball inside the fridge."
     ],
     [
      "open_and_store_arx_x5",
      "ARX X5",
      "Living room",
      2370,
      "Pick up the blue felt-tip pen, open the fridge door without putting the blue felt-tip pen down, then put the blue felt-tip pen inside the fridge."
     ],
     [
      "open_and_store_panda",
      "Franka Panda",
      "Bedroom",
      1013,
      "Pick up the ring, open the left cabinet door (left and right as seen from the robot) without putting the ring down, then put the ring inside the cabinet."
     ]
    ]
   },
   {
    "k": "Weigh down a button",
    "task": "L47",
    "success": {"pass": ["The button is pushed at least 80% of the way down.", "The object is what touches the button.", "The robot touches neither the button nor the object.", "The object, the arm and the button are all still."], "fail": []},
    "w": [
     [
      "weigh_down_a_button_xarm7",
      "xArm7",
      "Kitchen",
      5239,
      "Put the red mug on the button of the tap light so that the button stays pressed after you let go."
     ],
     [
      "weigh_down_a_button_panda",
      "Franka Panda",
      "Living room",
      9673,
      "Put the green two-cell box on the buzzer button so that the button stays pressed after you let go."
     ],
     [
      "weigh_down_a_button_arx_x5",
      "ARX X5",
      "Bedroom",
      8411,
      "Put the banana on the mushroom button so that the button stays pressed after you let go."
     ]
    ]
   }
  ],

  gallery: [
    ['RoboLab', 'simple', 'robolab_rubiks_cube', 'Put the Rubik’s cube in the red bowl'],
    ['RoboLab', 'simple', 'robolab_canned_food', 'Take the tuna can from the cluttered table and put it in the grey bin'],
    ['RoboLab', 'moderate', 'robolab_oranges', 'Put the second orange on the plate next to the first'],
    ['RoboDojo', '', 'robodojo_stack_blocks', 'Stack the blocks in the stated order: green, cyan, blue'],
    ['RoboDojo', '', 'robodojo_solve_equation', 'Solve “3 ? 0 = 3” by placing the “+” tile on the answer pad'],
    ['RoboDojo', '', 'robodojo_press_by_number', 'Press each button as many times as its card says'],
    ['LIBERO', 'spatial', 'libero_spatial_black_bowl', 'Pick up the black bowl next to the ramekin and place it on the plate'],
    ['LIBERO', 'goal', 'libero_goal_bowl_on_stove', 'Put the bowl on the stove'],
    ['LIBERO', 'long', 'libero_long_moka_pot', 'Turn on the stove and put the moka pot on it']
  ],

  general: [
    ['AIME 2026', '30×4', 98.3, 98.3, 0.0, -3.3, 3.3],
    ['GPQA Diamond', '198', 87.9, 88.9, 1.0, -2.5, 4.5],
    ['LiveCodeBench', '1055', 89.7, 90.0, 0.3, -1.1, 1.9],
    ['IFBench', '300', 83.3, 81.0, -2.3, -6.3, 1.7],
    ['MMMU val', '900', 82.0, 81.9, -0.1, -2.0, 1.7],
    ['MMMU-Pro standard', '1729', 76.5, 75.5, -1.0, -2.4, 0.5],
    ['MMMU-Pro vision', '1730', 75.1, 74.9, -0.2, -1.7, 1.2],
    ['RealWorldQA', '765', 83.4, 82.5, -0.9, -2.9, 0.9],
    ['ERQA', '400', 64.5, 66.0, 1.5, -2.2, 5.2]
  ]
};

window.RT.pv = {
  seg: [[0, 1], [1.7, 14], [4.8, 15], [24.2, 17], [25.2, 18], [30.0, 20], [30.6, 21], [33.0, 22]],
  geo: {
    O: [312.5, 292.5], ex: [10.0, 13.33], ey: [-19.5, 11.17],
    board: [[162, 277], [364.5, 169], [614, 389.5], [448.5, 540], [290, 540]],
    inset: [644, 357, 304, 171], insetFormula: [644, 410, 104, 34], insetFormula2: [644, 380, 130, 40]
  },
  holds: [
    { at: 1.7, steps: [
      { t: 2, viz: 'formula', h: 'Read the formula', p: 'From the wrist camera, where the formula board is in view: r = e^(sin θ) − 2cos(4θ), 0 ≤ θ ≤ 2π.', zoom: 'static/images/fig2/formula_zoom.jpg' },
      { t: 3, viz: 'plane', h: 'Fit the board plane', p: 'Fits a plane to the board’s points in the point cloud. The board is not quite level: normal ≈ [−0.013, 0.005, 1].' },
      { t: 8, viz: 'axes', from: 4, h: 'Find the axes and ticks', p: 'Locates the hand-drawn origin and the ±3 ticks on both axes, and reads which way +x and +y point from the arrowheads.' },
      { t: 10, viz: 'grid', from: 9, h: 'Map the board to the robot', p: 'Back-projects the ticks onto the plane: one board unit is 0.047 m, round-trip error ≈ 4 mm. Board units now map to robot coordinates.' },
      { t: 12, viz: 'plan', from: 11, to: 13, h: 'Check the plan on the image', p: 'Projects the planned curve onto the camera image and checks it against the drawn axes, then builds a 723-pose path.' }
    ] },
    { at: 4.8, t: 15, viz: 'pen', h: 'Draw the whole curve in one call', p: 'One move_tcp_path call sends the 723-pose path, 1.76 m of pen travel.' },
    { at: 24.2, t: 17, viz: 'plan', h: 'Check the result', p: 'ok=True, target reached, max tracking error 3 mm. Then it compares the plan with the drawing on the image.' },
    { at: 30.0, t: 20, viz: 'inset2', h: 'Read the second formula', p: 'y = 0.3 sin(4x) − 3, for −4 ≤ x ≤ 4. Its first program for this curve fails with a shape error, so it rebuilds the board map before drawing.' }
  ]
};

window.RT.bench = [
  { b: 'LIBERO',
    pool: { id: 'pool-chart-libero', env32: 30.7, env128: 41.5 },
    rows: [
    { k: 'PEAR*', v: 74.4, t: 'tr', note: 'LIBERO-only checkpoint' },
    { k: 'PRIME', v: 61.5, t: 'ours tl', tools: true },
    { k: 'PRIME', v: 56.5, t: 'ours' },
    { k: 'Base · code', v: 19.0, t: 'zs' },
    { k: 'Base · pose output', v: 1.6, t: 'zs' } ] },
  { b: 'RoboLab-120', rows: [
    { k: 'PRIME', v: 51.7, t: 'ours tl', tools: true },
    { k: 'PRIME', v: 46.4, t: 'ours' },
    { k: 'PEAR', v: 37.3, t: 'zs' },
    { k: 'Base · code', v: 25.8, t: 'zs' },
    { k: 'Base · pose output', v: 5.4, t: 'zs' } ] },
  { b: 'RoboDojo', rows: [
    { k: 'PRIME', v: 17.4, t: 'ours tl', tools: true },
    { k: 'PRIME', v: 11.7, t: 'ours' },
    { k: 'PEAR', v: 3.9, t: 'tr', note: '21/540; trained on 2 of its tasks' },
    { k: 'Base · code', v: 2.1, t: 'zs' } ] },
  { b: 'RoboCasa',
    pool: { id: 'pool-chart', env32: 16.7, env128: 30.2 },
    rows: [
    { k: 'PRIME', v: 33.3, t: 'ours' },
    { k: 'Base · code', v: 10.4, t: 'zs' } ] }
];
