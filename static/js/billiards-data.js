window.RT_BL = {
 "pts": {
  "red": [
   601.3,
   225.3
  ],
  "yel": [
   571.2,
   275.1
  ],
  "wht": [
   690.5,
   300.5
  ],
  "redm": [
   602.1,
   229.3
  ],
  "pocket": [
   325.9,
   587.8
  ],
  "Q": [
   557.0,
   184.7
  ],
  "G": [
   620.8,
   245.5
  ],
  "appr": [
   744.4,
   354.5
  ],
  "felt": [[300.3, 225.6], [966.0, 136.9], [1118.2, 435.7], [316.6, 557.9]]
 },
 "r": {
  "red": 14.3,
  "yel": 14.8,
  "wht": 16.2,
  "G": 14.8,
  "pocket": 29.4
 },
 "turns": 25,
 "motion": [
  18,
  20,
  25
 ],
 "phases": [
  [
   "Locate",
   1,
   5,
   "p0"
  ],
  [
   "Plan the bank shot",
   6,
   17,
   "p2"
  ],
  [
   "Position the paddle",
   18,
   24,
   "p4"
  ],
  [
   "Strike",
   25,
   25,
   "p3"
  ]
 ],
 "seg": [
  [
   0,
   17
  ],
  [
   0.08,
   18
  ],
  [
   1.42,
   19
  ],
  [
   1.62,
   20
  ],
  [
   2.36,
   24
  ],
  [
   2.46,
   25
  ]
 ],
 "holds": [
  {
   "at": 0,
   "steps": [
    {
     "from": 1,
     "to": 5,
     "h": "Locate the balls",
     "p": "It finds each ball by its colour and fits each ball centre (base frame, m): red (0.363, −0.049), yellow (0.413, −0.082), white (0.460, 0.007). The target pocket is at (0.666, −0.307).",
     "viz": "balls"
    },
    {
     "from": 6,
     "to": 17,
     "h": "Plan a one-cushion bank shot",
     "p": "The straight line from the red ball to the pocket passes 6.6 mm from the yellow ball, so it banks the red ball off the near cushion at (0.296, −0.087) into the pocket. The white ball must reach the ghost-ball position (0.386, −0.034), 83 mm away, and every path stays at least 54 mm from the yellow ball. It turns the paddle to yaw −150.6° to strike along that line.",
     "viz": "bank"
    }
   ]
  },
  {
   "at": 1.43,
   "t": 19,
   "h": "Check the wrist",
   "p": "The paddle face points along the strike as planned. The red ball is hidden behind the arm, but it has not moved.",
   "viz": "aim"
  },
  {
   "at": 2.37,
   "from": 21,
   "to": 24,
   "h": "Check the sweep",
   "p": "Before the one strike it checks the paddle along the whole strike path: it passes 34 mm from the red ball and 15 mm from the yellow ball.",
   "viz": "sweep"
  }
 ],
 "end": [
  "25 turns. 3 moved the arm. One strike.",
  "The red ball banks off the near cushion into the target pocket."
 ]
};
