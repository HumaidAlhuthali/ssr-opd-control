// Local development plugin: applies the pending poster changes (same script as ../figma-apply-pending.js,
// minus the MCP-only screenshot). Old figures are hidden, not deleted.
(async () => {
  try {
const D = [
["~A", "\" font-family=\"'STIX Two Text', serif\" font-size=\""],
["~B", "\" font-weight=\"400\" fill=\"#14242B\" text-anchor=\""],
["~C", "\" stroke=\"#14242B\" stroke-width=\""],
["~D", "\" font-family=\"'Source Sans 3', 'Source Sans Pro', sans-serif\" font-size=\""],
["~E", "\" font-weight=\"700\" fill=\"#14242B\" text-anchor=\""],
["~F", "\" stroke=\"#E0DCD3\" stroke-width=\"0.6\"/><line x1=\""],
["~G", "><text x=\""],
["~H", "\" font-weight=\"400\" fill=\"#5B676D\" text-anchor=\"start\">"],
["~I", "><line x1=\""],
["~J", "</text"],
["~K", "\" y=\""],
["~L", "\" fill=\""],
["~M", "\" y1=\""],
["~N", "\" x2=\""],
["~O", "\" y2=\""],
["~P", "\" height=\""],
["~Q", "><rect x=\""],
["~R", "width=\""],
["~S", "\" stroke"],
["~T", "\" font-weight=\"400~L#14242B\">"],
["~U", "~A9.5~Bmiddle\">"],
["~V", "~Estart\">"],
["~W", "~C0.8\"/~"],
["~X", "\" font-weight=\"700~L#FFFFFF\" text-anchor=\""],
["~Y", "~A10.5~"],
["~Z", "~S-dasharray=\""],
["~a", "~L#D0682A\"/"],
["~b", "~A11~Bend\">"],
["~c", "~L#2F6DB0\"/"],
["~d", "~S=\"#BEC3C5~S-~R0.7\"/~"],
["~e", "><circle cx=\""],
["~f", "~S=\"#E0DCD3~S-~R0.6\"/"],
["~g", "~C0.7\"/~"],
["~h", "\" font-weight=\"400~L#5B676D\""],
["~i", "~C1.1~Z2 2\"/~"],
["~j", "~L#FFFFFF~C1.3\"/~"],
["~k", "~A9.5~"],
["~l", "<svg xmlns=\"http://www.w3.org/2000/svg\" ~"],
["~m", "~A10~Bstart\">"],
["~n", "~P10~L#86BCE6\"/~"],
["~o", "~J~I10~M20.5~N564~O20.5~dG10~K33.5~D11.0~"],
["~p", "~A10.5\" font-weight=\"700~L#5B676D\" text-anchor=\"start\">Same "]
];
const ex = s => { for (let i = D.length - 1; i >= 0; i--) s = s.split(D[i][0]).join(D[i][1]); return s; };
const fnv = s => { let h = 0x811c9dc5; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; } return h; };
const S = {
fig5: "~lR1220~P176\" viewBox=\"0 0 1220 176\"~G0~K14~D14~V(a) PEAR does less of the work each round~J~I0~M19.5~N293.0~O19.5~dG0~K32.0~D10.5~HIn-loop training episodes on starts 2–9, per round~J~Q36.7~K37.2\" ~R9~P9~a~G49.7~K45~mstudent~J~Q93.4~K37.2\" ~R9~P9~c~G106.4~K45~mPEAR demo~J~Q170.1~K37.2\" ~R9~P9~L#6B2C53\"/~G183.1~K45~mPEAR single-step~J~G43.7~K61~A10~VWho chose the robot’s actions~J~G37.7~K74~YBend\">Round 1~J~Q43.7~K65\" ~R82.7~P11~c~Q127.4~K65\" ~R165.6~P11~a~G46.7~K73.6~kXstart\">33%~J~G290.0~K73.6~kXend\">67%~J~G37.7~K88~YBend\">Round 2~J~Q43.7~K79\" ~R33.5~P11~c~Q78.2~K79\" ~R214.8~P11~a~G46.7~K87.6~kXstart\">13%~J~G290.0~K87.6~kXend\">87%~J~G43.7~K104~A10~VPEAR calls~J~G37.7~K117~YBend\">Round 1~J~" +
"Q43.7~K108\" ~R103.5~P11~c~Q148.2~K108\" ~R4.9~P11~L#6B2C53\"/~G157.1~K116.8~YV66~J~G171.5~K116.8~kH= 63 demo + 3 single-step~J~G37.7~K131~YBend\">Round 2~J~Q43.7~K122\" ~R65.7~P11~c~Q110.4~K122\" ~R9.8~P11~L#6B2C53\"/~G124.2~K130.8~YV46~J~G138.6~K130.8~kH= 40 demo + 6 single-step~J~I43.7~M65~N43.7~O90~WI43.7~M105~N43.7~O133~WG0~K152.0~D10.5~TThe student solved 3/8 → 4/8 of these episodes. PEAR demo~J~G0~K164.5~D10.5~Trequests were capped at 3, then 2.~J~G309.0~K14~D14~V(b) Learning adds only 3 ms to decisions~J~I309.0~M19.5~N602.0~O19.5~dG309.0~K32.0~D10.5~HSlowest 1% of decisions (p99), with the share late~J~I462.6~M46~N462.6~O121~F535.7~M46~N535.7~O121~f~G420.1~K58.2~YBend\">Student alone~J~Q426." +
"1~K49\" ~R75.8~P12~L#86BCE6\"/~G430.1~K58~kV103.7 ms~J~G602.0~K58.2~YBend\">1.9% late~J~G420.1~K77.2~YBend\">+ learning, scheduled~J~Q426.1~K68\" ~R78.1~P12~a~G430.1~K77~kXstart\">106.9 ms~J~G602.0~K77.2~YEend\">5.1% late~J~G420.1~K96.2~YBend\">+ learning, unscheduled~J~Q426.1~K87\" ~R111.1~P12~c~G430.1~K96~kXstart\">152.1 ms~J~G602.0~K96.2~YBend\">45% late~J~G420.1~K115.2~YBend\">+ learning on the CPU~J~Q426.1~K106\" ~R120.5~P12~L#6B2C53\"/~G430.1~K115~kXstart\">164.9 ms~J~G602.0~K115.2~YBend\">58% late~J~I426.1~M46~N554.0~O46~gI554.0~M46~N554.0~O121~gI426.1~M46~N426.1~O121~gI426.1~M121~N554.0~O121~gI499.2~M43~N499.2~O121~C1.0~Z3 2\"/~G499.2~K41~kEmiddle\">100 ms deadline~J~I426.1~M121~N426.1~O124~WG426.1~K1" +
"33.0~U0~J~I462.6~M121~N462.6~O124~WG462.6~K133.0~U50~J~I499.2~M121~N499.2~O124~WG499.2~K133.0~kEmiddle\">100~J~I535.7~M121~N535.7~O124~WG535.7~K133.0~U150 ms~J~G309.0~K147.0~D10.5~TScheduled learning still finished 8 of the 10 rounds unscheduled~J~G309.0~K159.5~D10.5~Tdid; model swaps took 6.6 ms. Not zero misses: the student alone~J~G309.0~K172.0~D10.5~Tis late 1.9% of the time.~J~G618.0~K14~D14~V(c) Best result with only 24 teacher states~J~I618.0~M19.5~N911.0~O19.5~dG618.0~K32.0~D10.5~HSuccesses on starts 30–49 (of 20) vs teacher-labelled states~J~I626.1~M41.7~N646.1~O41.7~S=\"#D0682A~S-~R1.6\"/~e636.1\" cy=\"41.7\" r=\"3.3~a~G650.1~K45~mour loop~J~Q698.6~K38.7\" ~R5.9~P5.9~c~G709.6~K45~mPEAR dem" +
"os only~J><path d=\"M802.2 37.9 L806.0 44.4 L798.4 44.4 Z~L#6B2C53\"/~G810.2~K45~msingle-step labels only~J~I640.0~M90.0~N909.0~O90.0~F640.0~M56.0~N909.0~O56.0~f~Q740.0~K66.6\" ~R5.9~P5.9~c~Q748.5~K76.8\" ~R5.9~P5.9~c~Q757.1~K76.8\" ~R5.9~P5.9~c~Q881.7~K110.8\" ~R5.9~P5.9~c><path d=\"M751.5 113.4 L755.3 119.9 L747.7 119.9 Z~L#6B2C53\"/><path d=\"M893.9 113.4 L897.7 119.9 L890.1 119.9 Z~L#6B2C53\"/~G766.1~K78.0~kH32 demos, 3 seeds~J~G883.3~K107.8~kh text-anchor=\"end\">53 demos~J><polyline points=\"659.7,107.0 679.4,79.8 699.0,66.2~Lnone~S=\"#D0682A~S-~R1.8~S-linejoin=\"round\"/~e659.7\" cy=\"107.0\" r=\"3.3~a~e679.4\" cy=\"79.8\" r=\"3.3~a~e699.0\" cy=\"66.2\" r=\"3.3~a~G665.7~K110.3~kBstart\">warm start 5~J~G685.4~K89." +
"8~kBstart\">round 1: 13~J~G705.0~K68.2~kVround 2: 17~J~I640.0~M53~N640.0~O124~WI640.0~M124~N909.0~O124~WI637.0~M124.0~N640.0~O124.0~WG635.0~K127.1~kBend\">0~J~I637.0~M90.0~N640.0~O90.0~WG635.0~K93.1~kBend\">10~J~I637.0~M56.0~N640.0~O56.0~WG635.0~K59.1~kBend\">20~J~I672.8~M124~N672.8~O127~WG672.8~K136.0~U20~J~I738.4~M124~N738.4~O127~WG738.4~K136.0~U30~J~I804.0~M124~N804.0~O127~WG804.0~K136.0~U40~J~I869.6~M124~N869.6~O127~WG869.6~K136.0~U50~J~G618.0~K151.0~D10.5~TNot matched: loop models train 1,600 steps and are picked by the~J~G618.0~K163.5~D10.5~Tgate; offline ones 400.~J~G927.0~K14~D14~V(d) 25% → 77.5% success in 78 minutes~J~I927.0~M19.5~N1220.0~O19.5~dG927.0~K32.0~D10.5~HMinutes since the lo" +
"op started; ▼ deployed model, successes /40~J~Q929.0~K66\" ~R4.4~P15~a~Q933.4~K66\" ~R43.7~P15~c~Q977.1~K66\" ~R53.1~P15~L#E6E2DA\"/~Q1031.1~K66\" ~R100.4~P15~L#EAAA7E\"/~Q1134.7~K66\" ~R6.3~P15~a~Q1141.0~K66\" ~R28.7~P15~c~Q1170.5~K66\" ~R36.1~P15~L#EAAA7E\"/~I929.0~M66~N1206.6~O66~C0.6\"/~I1206.6~M66~N1206.6~O81~C0.6\"/~I929.0~M66~N929.0~O81~C0.6\"/~I929.0~M81~N1206.6~O81~C0.6\"/~I1030.7~M63~N1030.7~O84~C1.5\"/~I1170.1~M63~N1170.1~O84~C1.5\"/~G1027.2~K61~kBend\">train: 15 s~J><path d=\"M929.0 63.0 L932.5 57.1 L925.5 57.1 Z~L#14242B\"/~G925.5~K53~YV10/40~J><path d=\"M1109.0 63.0 L1112.5 57.1 L1105.5 57.1 Z~L#14242B\"/~G1109.0~K53~YEmiddle\">24/40~J><path d=\"M1196.6 63.0 L1200.0 57.1 L1193.1 57.1 Z~L#14242B\"/~G12" +
"00.1~K53~YEend\">31/40~J><path d=\"M929.0 86 V89 H1131.5 V86~Lnone~WG1030.2~K100~A10~Bmiddle\">Round 1 · 57 min~J><path d=\"M1134.7 86 V89 H1206.6 V86~Lnone~WG1170.7~K100~A10~Bmiddle\">Round 2 · 20 min~J~Q990.5~K113.2\" ~R9~P9~a~G1003.5~K121~mstudent episodes~J~Q1085.6~K113.2\" ~R9~P9~c~G1098.6~K121~mteacher labels~J~Q983.4~K126.2\" ~R9~P9~L#EAAA7E\"/~G996.4~K134~mtest episodes~J~Q1061.5~K126.2\" ~R9~P9~L#E6E2DA\"/~G1074.5~K134~mwaiting on other jobs~J~G927.0~K153.0~D10.5~T103 of the 112 teacher calls went to 5 full demos that all failed and~J~G927.0~K165.5~D10.5~Twere not used.~J></svg>",
fig4b: "~lR574~P309\" viewBox=\"0 0 574 309\"~G10~K15~D14.5~V(a) Slowest 1% of decisions, alone vs while learning~oH2.2B student. Each pair runs on one machine; the pairs differ in machine and setup (matched test: §5).~J~I379.1~M37.5~N379.1~O102.5~F470.6~M37.5~N470.6~O102.5~f~G188.2~K49.1~bRTX 4090 · student alone~J~Q196.2~K40.5\" ~R70.1~nG293.6~K48.8~YV76.7 ms~J~G188.2~K64.1~bRTX 4090 · + scheduled GPU training~J~Q196.2~K55.5\" ~R83.9~P10~a~G293.6~K63.8~YV91.7 ms~J~G331.6~K63.8~YH· 1.2× slower~J~G188.2~K83.1~bL40S · student alone~J~Q196.2~K74.5\" ~R44.4~nG293.6~K82.8~YV48.6 ms~J~G188.2~K98.1~bL40S · + unscheduled CPU training~J~Q196.2~K89.5\" ~R360.2~P10~L#6B2C53\"/~G450.2~K97.8~YXstart\">393.9 ms~J~G493.4~" +
"K97.8~A10.5\" font-weight=\"400~L#FFFFFF\" text-anchor=\"start\">· 8.1× slower~J~I196.2~M37.5~N562~O37.5~gI562~M37.5~N562~O102.5~gI196.2~M37.5~N196.2~O102.5~gI196.2~M102.5~N562~O102.5~gI287.6~M35.5~N287.6~O104.5~C1.0~Z3 2\"/~I196.2~M102.5~N196.2~O105.5~WG196.2~K114.5~U0~J~I287.6~M102.5~N287.6~O105.5~WG287.6~K114.5~kEmiddle\">100 ms limit~J~I379.1~M102.5~N379.1~O105.5~WG379.1~K114.5~U200~J~I470.6~M102.5~N470.6~O105.5~WG470.6~K114.5~U300~J~I562.0~M102.5~N562.0~O105.5~WG562.0~K114.5~kBend\">400 ms~J~G10~K130.5~D12~TScheduled learning slows decisions only 1.2× and stays under 100 ms; unscheduled CPU training: 8.1×.~J~G10~K162.0~D14.5~V(b) How long each job takes (log scale)~J~I10~M167.5~N564~O167.5~dG10" +
"~K180.5~D11.0~HBars start at 0.1 ms. RTX 4090, except PEAR (separate H200 server, n = 87 calls).~J~I246.3~M184.5~N246.3~O260.5~F296.4~M184.5~N296.4~O260.5~F396.6~M184.5~N396.6~O260.5~F446.7~M184.5~N446.7~O260.5~F496.8~M184.5~N496.8~O260.5~F546.9~M184.5~N546.9~O260.5~f~G188.2~K196.1~bone training step~J~Q196.2~K187.5\" ~R55.0~P10~L#EAAA7E\"/~G257.2~K195.8~YV1.25 ms~J~G188.2~K211.1~bload a new model~J~Q196.2~K202.5\" ~R97.9~P10~L#EAAA7E\"/~G300.1~K210.8~YV9 ms~J~G188.2~K226.1~bstudent decision (slowest 1%)~J~Q196.2~K217.5\" ~R148.4~P10~a~G352.5~K225.8~YV91.7 ms~J~G188.2~K241.1~bPEAR teacher answer~J~Q196.2~K232.5\" ~R292.4~P10~c~I488.6~M237.5~N513.4~O237.5~C1.1\"/~I513.4~M234.0~N513.4~O241.0~C1.1\"/~G" +
"482.6~K240.8~YXend\">69 s median · 215 s p95~J~G188.2~K256.1~bfull PEAR demonstration~J~Q196.2~K247.5\" ~R348.4~nQ544.6~K248.0\" ~R10.6~P9~Lnone~S=\"#2F6DB0~S-~R1~Z3 2\"/~G436.6~K255.8~YV15–25 min (estimate)~J~G434.1~K255.8~D10.5~Eend\">≈~J~I196.2~M184.5~N562~O184.5~gI562~M184.5~N562~O260.5~gI196.2~M184.5~N196.2~O260.5~gI196.2~M260.5~N562~O260.5~gI346.5~M182.5~N346.5~O262.5~C1.0~Z3 2\"/~I196.2~M260.5~N196.2~O263.5~WG196.2~K272.5~U0.1 ms~J~I246.3~M260.5~N246.3~O263.5~WG246.3~K272.5~U1 ms~J~I296.4~M260.5~N296.4~O263.5~WG296.4~K272.5~U10 ms~J~I346.5~M260.5~N346.5~O263.5~WG346.5~K272.5~kEmiddle\">100 ms limit~J~I396.6~M260.5~N396.6~O263.5~WG396.6~K272.5~U1 s~J~I446.7~M260.5~N446.7~O263.5~WG446.7~K272.5~" +
"U10 s~J~I496.8~M260.5~N496.8~O263.5~WG496.8~K272.5~U100 s~J~I546.9~M260.5~N546.9~O263.5~WG546.9~K272.5~U1000 s~J~G10~K288.5~D12~TTraining steps and model loads take milliseconds, so they fit between decisions. One PEAR answer takes about~J~G10~K303.0~D12~T700× the 100 ms limit, so teacher labels, not GPU time, are the scarce resource.~J></svg>",
fig3: "~lR574~P284\" viewBox=\"0 0 574 284\"~G10~K15~D14.5~V(c) Three uncertainty signals on the same 2.2B student~oH278 states on 20 starts of its own task vs 201 on 10 starts of an unseen task. Dashed: our bar.~J~G185.0~K50~YEmiddle\">Tracks real mistakes (ρ)~J~I169.0~M55~N169.0~O101~F223.2~M55~N223.2~O101~f~G108.8~K66.6~bLaplace (chosen)~J~Q114.8~K58\" ~R67.4~P10~a~G186.2~K66.4~YV0.62~J~G108.8~K81.6~b5-head disagreement~J~Q114.8~K73\" ~R41.0~P10~c~G159.8~K81.4~YV0.38~J~G108.8~K96.6~bMixture spread~J~Q114.8~K88\" ~R28.2~nG147.0~K96.4~YV0.26~J~I114.8~M55~N255.2~O55~gI255.2~M55~N255.2~O101~gI114.8~M55~N114.8~O101~gI114.8~M101~N255.2~O101~gI114.8~M101~N114.8~O104~WG114.8~K113.0~U0~J~I169.0~M101~N169.0~O104" +
"~WG169.0~K113.0~U0.5~J~I223.2~M101~N223.2~O104~WG223.2~K113.0~U1~J~G339.4~K50~YEmiddle\">Separates unseen (AUROC)~J~I377.6~M55~N377.6~O101~f~Q269.2~K58\" ~R52.9~P10~a~G326.1~K66.4~YV0.74~J~Q269.2~K73\" ~R39.7~P10~c~G316.6~K81.4~YV0.68~J~Q269.2~K88\" ~R39.7~nG316.6~K96.4~YV0.68~J~I269.2~M55~N409.6~O55~gI409.6~M55~N409.6~O101~gI269.2~M55~N269.2~O101~gI269.2~M101~N409.6~O101~gI312.6~M53~N312.6~O103~C1.0~Z3 2\"/~I269.2~M101~N269.2~O104~WG269.2~K113.0~kBstart\">0.5 = chance~J~I377.6~M101~N377.6~O104~WG377.6~K113.0~U1~J~G493.8~K50~YEmiddle\">Fires on unseen states~J~I477.8~M55~N477.8~O101~F532.0~M55~N532.0~O101~f~Q423.6~K58\" ~R60.7~P10~a~G493.9~K66.4~YV22%~J~Q423.6~K73\" ~R66.1~P10~c~G493.7~K81.4~YV24%~J~" +
"Q423.6~K88\" ~R94.3~nG521.9~K96.4~YV35%~J~I423.6~M55~N564.0~O55~gI564.0~M55~N564.0~O101~gI423.6~M55~N423.6~O101~gI423.6~M101~N564.0~O101~gI489.9~M53~N489.9~O103~C1.0~Z3 2\"/~I423.6~M101~N423.6~O104~WG423.6~K113.0~U0~J~I477.8~M101~N477.8~O104~WG477.8~K113.0~U20%~J~I532.0~M101~N532.0~O104~WG532.0~K113.0~U40%~J~G10~K134.0~D14.5~V(d) Teacher rescues mid-episode~J~I10~M139.5~N277.0~O139.5~dG10~K152.0~D11~h>Success on 40 starts, one seed. All rescue data: 1 clean~J~G10~K165.0~D11~h>rescue in 9 tries.~J~I177.6~M172.0~N177.6~O252.0~F237.0~M172.0~N237.0~O252.0~f~G112.1~K183.6~bWarm start (18 states)~J~Q118.1~K175.0\" ~R29.7~nG151.8~K183.4~YV10/40~J~G112.1~K198.6~b+ all clean rescues~J~Q118.1~K190.0\" ~R5" +
".9~P10~L#EAAA7E\"/~G128.0~K198.4~YV2/40~J~G112.1~K213.6~b+ filtered rescues~J~Q118.1~K205.0\" ~R29.7~P10~a~G151.8~K213.4~YV10/40~J~G112.1~K232.6~bFull demos (32 states)~J~Q118.1~K224.0\" ~R80.3~P10~c~G202.4~K232.4~YV27/40~J~G112.1~K247.6~b+ filtered rescues~J~Q118.1~K239.0\" ~R44.6~P10~a~G166.7~K247.4~YV15/40~J~I118.1~M172.0~N277.0~O172.0~gI277.0~M172.0~N277.0~O252.0~gI118.1~M172.0~N118.1~O252.0~gI118.1~M252.0~N277.0~O252.0~gI118.1~M252.0~N118.1~O255.0~WG118.1~K264.1~U0~J~I177.6~M252.0~N177.6~O255.0~WG177.6~K264.1~U20~J~I237.0~M252.0~N237.0~O255.0~WG237.0~K264.1~U40~J~G10~K278.1~D12~TRescues never beat the model they were added to.~J~G297.0~K134.0~D14.5~V(e) Which deploy check works?~J~I297.0~M1" +
"39.5~N564.0~O139.5~dG297.0~K152.0~D11~h>Spearman ρ with success on other starts; 9 vs 29 heads,~J~G297.0~K165.0~D11~h>not matched.~J~I464.4~M172.0~N464.4~O203.0~F524.0~M172.0~N524.0~O203.0~f~G398.8~K183.6~bLabel loss (open loop)~J~Q404.8~K175.0\" ~R16.7~nG425.5~K183.4~YV0.14~J~G398.8~K198.6~b20 real episodes~J~Q404.8~K190.0\" ~R100.1~P10~a~G508.9~K198.4~YV0.84~J~I404.8~M172.0~N564.0~O172.0~gI564.0~M172.0~N564.0~O203.0~gI404.8~M172.0~N404.8~O203.0~gI404.8~M203.0~N564.0~O203.0~gI404.8~M203.0~N404.8~O206.0~WG404.8~K215.1~U0~J~I464.4~M203.0~N464.4~O206.0~WG464.4~K215.1~U0.5~J~I524.0~M203.0~N524.0~O206.0~WG524.0~K215.1~U1~J~G297.0~K229.1~D12~TLabel loss approved a 16/20 → 3/20 regression.~J></svg>",
fig2: "~lR574~P728\" viewBox=\"0 0 574 728\"~G10~K15~D14.5~V(a) Loss: only two-draw NLL beats its warm start~oHNative success of the 2.2B student on held-out starts; the dashed tick on each bar is its warm start.~J~Q48.0~K44.0\" ~R9~P9~c~G61.0~K52~YBstart\">full demonstrations~J~Q160.0~K44.0\" ~R9~P9~a~G173.0~K52~YBstart\">demos + single-step corrections~J~Q325.8~K44.0\" ~R9~P9~L#6B2C53\"/~G338.8~K52~YBstart\">corrections only~J~I426.3~M42.5~N426.3~O54.5~iG434.3~K52~YBstart\">warm start~J~e498.4\" cy=\"48.5\" r=\"3.3~jG506.4~K52~YBstart\">seed~J~I287.0~M75~N287.0~O92~F354.0~M75~N354.0~O92~F421.0~M75~N421.0~O92~F488.0~M75~N488.0~O92~F287.0~M92~N287.0~O109~F354.0~M92~N354.0~O109~F421.0~M92~N421.0~O109~F488.0~M92~N48" +
"8.0~O109~F287.0~M123~N287.0~O140~F354.0~M123~N354.0~O140~F421.0~M123~N421.0~O140~F488.0~M123~N488.0~O140~F287.0~M140~N287.0~O157~F354.0~M140~N354.0~O157~F421.0~M140~N421.0~O157~F488.0~M140~N488.0~O157~F287.0~M157~N287.0~O174~F354.0~M157~N354.0~O174~F421.0~M157~N421.0~O174~F488.0~M157~N488.0~O174~F287.0~M174~N287.0~O191~F354.0~M174~N354.0~O191~F421.0~M174~N421.0~O191~F488.0~M174~N488.0~O191~f~G10~K75~p32 demonstration states · N = 40~J~G214~K87~bMSE (DAgger-style)~J~Q220~K78\" ~R92.1~P11~c~I295.4~M76.5~N295.4~O90.5~iG319.1~K87~A11~V27.5%~J~G350.9~K87~A10~H+5 pp~J~G214~K104~bTwo-draw NLL · 3 seeds~J~Q220~K95\" ~R215.1~P11~c~I435.1~M100.5~N454.5~O100.5~C1.0\"/~e404.2\" cy=\"100.5\" r=\"2.6~je446.1\" cy" +
"=\"100.5\" r=\"2.6~je454.5\" cy=\"100.5\" r=\"2.6~jI303.8~M93.5~N303.8~O107.5~iG461.5~K104~A11~V64.2%~J~G493.3~K104~A10~H+39.2 pp~J~G10~K123~pcorrections pool, from the warm start · N = 20~J~G214~K135~bMSE · 10 teacher calls~J~I220~M126~N220~O137~S=\"#D0682A~S-~R2\"/~I303.8~M124.5~N303.8~O138.5~iG227.0~K135~A11~V0%~J~G244.9~K135~A10~H−25 pp~J~G214~K152~bOne-draw NLL · 10 calls~J~Q220~K143\" ~R16.8~P11~a~I303.8~M141.5~N303.8~O155.5~iG309.8~K152~A11~V5%~J~G327.7~K152~A10~H−20 pp~J~G214~K169~bTwo-draw NLL · 5 states, 10 calls~J~Q220~K160\" ~R117.2~P11~a~I303.8~M158.5~N303.8~O172.5~iG344.2~K169~A11~V35%~J~G367.5~K169~A10~H+10 pp~J~G214~K186~bTwo-draw NLL · 10 states, 20 calls~J~Q220~K177\" ~R16.8~P11~a~I303" +
".8~M175.5~N303.8~O189.5~iG309.8~K186~A11~V5%~J~G327.7~K186~A10~H−20 pp~J~I220~M61~N220~O191~WI220~M191~N488.0~O191~WI220.0~M191~N220.0~O194~WG220.0~K203.0~U0%~J~I287.0~M191~N287.0~O194~WG287.0~K203.0~U20%~J~I354.0~M191~N354.0~O194~WG354.0~K203.0~U40%~J~I421.0~M191~N421.0~O194~WG421.0~K203.0~U60%~J~I488.0~M191~N488.0~O194~WG488.0~K203.0~U80%~J~G10~K224.0~D12~TOn the same demonstrations, two-draw NLL adds 39 points and MSE adds 5. At 10 teacher calls, two draws on~J~G10~K238.5~D12~T5 states beat one draw on 10 (35% vs 5%, p = 0.03), though that arm also had fewer corrected states.~J~G10~K267.5~D14.5~V(b) Teacher data: full demonstrations beat every mix~J~I10~M273.0~N564~O273.0~dG10~K286.0~D11." +
"0~H2.2B, two-draw NLL, 32 states, N = 40 unless noted. † Separate runs with other recipes.~J~I287.0~M291.5~N287.0~O308.5~F354.0~M291.5~N354.0~O308.5~F421.0~M291.5~N421.0~O308.5~F488.0~M291.5~N488.0~O308.5~F287.0~M308.5~N287.0~O325.5~F354.0~M308.5~N354.0~O325.5~F421.0~M308.5~N421.0~O325.5~F488.0~M308.5~N488.0~O325.5~F287.0~M325.5~N287.0~O342.5~F354.0~M325.5~N354.0~O342.5~F421.0~M325.5~N421.0~O342.5~F488.0~M325.5~N488.0~O342.5~F287.0~M342.5~N287.0~O359.5~F354.0~M342.5~N354.0~O359.5~F421.0~M342.5~N421.0~O359.5~F488.0~M342.5~N488.0~O359.5~F287.0~M359.5~N287.0~O376.5~F354.0~M359.5~N354.0~O376.5~F421.0~M359.5~N421.0~O376.5~F488.0~M359.5~N488.0~O376.5~f~G214~K303.5~bFull demonstrations · 3 seeds~J~" +
"Q220~K294.5\" ~R215.1~P11~c~I435.1~M300.0~N454.5~O300.0~C1.0\"/~e404.2\" cy=\"300.0\" r=\"2.6~je446.1\" cy=\"300.0\" r=\"2.6~je454.5\" cy=\"300.0\" r=\"2.6~jI303.8~M293.0~N303.8~O307.0~iG461.5~K303.5~A11~V64.2%~J~G493.3~K303.5~A10~H+39.2 pp~J~G214~K320.5~b18 demos + 14 corrections~J~Q220~K311.5\" ~R58.6~P11~a~I303.8~M310.0~N303.8~O324.0~iG309.8~K320.5~A11~V17.5%~J~G341.6~K320.5~A10~H−7.5 pp~J~G214~K337.5~bSame pool, demos weighted 4× †~J~Q220~K328.5\" ~R125.6~P11~L#EAAA7E\"/~I303.8~M327.0~N303.8~O341.0~iG352.6~K337.5~A11~V37.5%~J~G384.4~K337.5~A10~H+12.5 pp~J~G214~K354.5~bDemos + corrections, trust-region †~J~Q220~K345.5\" ~R184.2~P11~L#EAAA7E\"/~I303.8~M344.0~N303.8~O358.0~iG411.2~K354.5~A11~V55%~J~G434.5~K35" +
"4.5~A10~H+30 pp~J~G214~K371.5~bCorrections only, no replay · N = 20 †~J~I220~M362.5~N220~O373.5~S=\"#6B2C53~S-~R2\"/~I303.8~M361.0~N303.8~O375.0~iG227.0~K371.5~A11~V0%~J~G244.9~K371.5~A10~H−25 pp~J~I220~M291.5~N220~O376.5~WI220~M376.5~N488.0~O376.5~WI220.0~M376.5~N220.0~O379.5~WG220.0~K388.5~U0%~J~I287.0~M376.5~N287.0~O379.5~WG287.0~K388.5~U20%~J~I354.0~M376.5~N354.0~O379.5~WG354.0~K388.5~U40%~J~I421.0~M376.5~N421.0~O379.5~WG421.0~K388.5~U60%~J~I488.0~M376.5~N488.0~O379.5~WG488.0~K388.5~U80%~J~G10~K409.5~D12~TAt equal state counts, full demonstrations lead (64%); mixing in single-step corrections costs 9–47 points and~J~G10~K424.0~D12~Tcorrections alone collapse to 0%. A matched corrections re" +
"-test (3 seeds) is in progress.~J~G10~K453.0~D14.5~V(c) Sample efficiency: success vs teacher-labeled states~J~I10~M458.5~N564~O458.5~dG10~K471.5~D11.0~H2.2B, starts 30–49 (N = 20), one seed, fresh fit at each budget. Every arm is shown.~J~I10~M484.5~N30~O484.5~C1.6\"/~e20\" cy=\"484.5\" r=\"3.3~L#14242B\"/~G34~K488.0~YBstart\">two-draw NLL~J~I111.0~M484.5~N131.0~O484.5~C1.6~Z5 3\"/~Q118.0~K481.5\" ~R5.9~P5.9~L#14242B\"/~G135.0~K488.0~YBstart\">MSE~J~G174.2~K488.0~YHhollow = warm start, shared by both pools~J~I46~M597.5~N330~O597.5~F46~M565.0~N330~O565.0~F46~M532.5~N330~O532.5~F46~M500.0~N330~O500.0~f><path d=\"M60.0 597.5 L162.4 526.0 L316.0 610.5~Lnone~S=\"#2F6DB0~S-~R1.8\"/~e162.4\" cy=\"526.0\" r=\"3.4~c~" +
"e316.0\" cy=\"610.5\" r=\"3.4~c><path d=\"M60.0 610.5 L162.4 604.0 L316.0 617.0~Lnone~S=\"#2F6DB0~S-~R1.8~Z5 3\"/~Q159.3~K600.9\" ~R6.1~P6.1~c~Q312.9~K613.9\" ~R6.1~P6.1~c><path d=\"M60.0 597.5 L162.4 617.0 L316.0 617.0~Lnone~S=\"#D0682A~S-~R1.8\"/~e162.4\" cy=\"617.0\" r=\"3.4~a~e316.0\" cy=\"617.0\" r=\"3.4~a><path d=\"M60.0 610.5 L162.4 630.0 L316.0 623.5~Lnone~S=\"#D0682A~S-~R1.8~Z5 3\"/~Q159.3~K626.9\" ~R6.1~P6.1~a~Q312.9~K620.4\" ~R6.1~P6.1~a~e60.0\" cy=\"597.5\" r=\"3.4~jQ56.9~K607.4\" ~R6.1~P6.1~je162.4\" cy=\"526.0\" r=\"8~Lnone~C1\"/~G174.4~K530.0~A11~V80% peak~J~I46~M496.0~N46~O630.0~WI46~M630.0~N330~O630.0~WI43~M630.0~N46~O630.0~WG41~K633.1~kBend\">0%~J~I43~M597.5~N46~O597.5~WG41~K600.6~kBend\">25%~J~I43~M565.0~N46~" +
"O565.0~WG41~K568.1~kBend\">50%~J~I43~M532.5~N46~O532.5~WG41~K535.6~kBend\">75%~J~I43~M500.0~N46~O500.0~WG41~K503.1~kBend\">100%~J~I60.0~M630.0~N60.0~O633.0~WG60.0~K643.0~YBmiddle\">18~J~G60.0~K656.0~A10~h text-anchor=\"middle\">(2 demos)~J~I162.4~M630.0~N162.4~O633.0~WG162.4~K643.0~YBmiddle\">32~J~G162.4~K656.0~A10~h text-anchor=\"middle\">(3 demos)~J~I316.0~M630.0~N316.0~O633.0~WG316.0~K643.0~YBmiddle\">53~J~G316.0~K656.0~A10~h text-anchor=\"middle\">(4 demos)~J~G188.0~K670.0~YBmiddle\">teacher-labeled states~J~G350~K508.0~A11.5~VPeak success (states needed)~J~I350~M524.0~N370~O524.0~S=\"#2F6DB0~S-~R1.6\"/~e360\" cy=\"524.0\" r=\"3.3~c~G376~K528.0~A11~HDemos, two-draw NLL~J~G376~K541.0~A11.5~V80% at 32~J~I350" +
"~M554.0~N370~O554.0~S=\"#2F6DB0~S-~R1.6~Z5 3\"/~Q357.0~K551.0\" ~R5.9~P5.9~c~G376~K558.0~A11~HDemos, MSE~J~G376~K571.0~A11.5~V20% at 32~J~I350~M584.0~N370~O584.0~S=\"#D0682A~S-~R1.6\"/~e360\" cy=\"584.0\" r=\"3.3~a~G376~K588.0~A11~HMix, two-draw NLL~J~G376~K601.0~A11.5~Vno gain (25% at 18)~J~I350~M614.0~N370~O614.0~S=\"#D0682A~S-~R1.6~Z5 3\"/~Q357.0~K611.0\" ~R5.9~P5.9~a~G376~K618.0~A11~HMix, MSE~J~G376~K631.0~A11.5~Vno gain (15% at 18)~J~G10~K690.0~D12~TOnly demonstrations with two-draw NLL improve with more labels: one extra demonstration (14 states) lifts~J~G10~K704.5~D12~Tsuccess from 25% to 80%. The 53-state pool adds a fumbled demonstration (22.5% once cleaned, N = 40). The~J~G10~K719.0~D12~T500M " +
"student gains at most one start in any arm.~J></svg>"
};
const HS = {"fig5": [801743642, 17952], "fig4b": [2700659096, 10625], "fig3": [946451322, 13470], "fig2": [505540403, 25720]};
for (const k in HS) { const e = ex(S[k]); if (e.length !== HS[k][1] || fnv(e) !== HS[k][0]) throw new Error('payload copy error in ' + k + ': ' + e.length + ' / ' + fnv(e)); }
const get = async id => { const n = await figma.getNodeByIdAsync(id); if (!n) throw new Error('missing ' + id); return n; };
const dec = s => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&#39;/g, "'").replace(/&amp;/g, '&');
const specOf = svg => { const re = /<text [^>]*font-family="([^"]*)"[^>]*font-weight="(\d+)"[^>]*>([^<]*)<\/text>/g; const o = []; let m; while ((m = re.exec(svg))) o.push([dec(m[3]), m[1].includes('STIX') ? 'STIX Two Text' : 'Source Sans 3', +m[2] >= 600 ? 'Bold' : 'Regular']); return o; };
const words = a => a.flatMap(s => s.split(/\s+/).filter(Boolean));
const diff = (x, y) => { const c = {}; for (const w of y) c[w] = (c[w] || 0) + 1; const r = []; for (const w of x) { if (c[w]) c[w]--; else r.push(w); } return r; };
const loadAll = async n => { const fs = new Set(); const ts = n.type === 'TEXT' ? [n] : n.findAllWithCriteria({ types: ['TEXT'] }); for (const t of ts) for (const s of t.getStyledTextSegments(['fontName'])) fs.add(JSON.stringify(s.fontName)); for (const f of fs) await figma.loadFontAsync(JSON.parse(f)); };
await Promise.all([['Source Sans 3', 'Regular'], ['Source Sans 3', 'Bold'], ['STIX Two Text', 'Regular'], ['STIX Two Text', 'Bold']].map(([family, style]) => figma.loadFontAsync({ family, style })));
const report = {};
{ let pg = await get('1:2'); while (pg.type !== 'PAGE') pg = pg.parent; await pg.loadAsync(); if (figma.currentPage !== pg) await figma.setCurrentPageAsync(pg); }
async function place(key, svgT, old, o) {
  const svg = ex(svgT), spec = specOf(svg);
  if (spec.length !== (svg.match(/<text /g) || []).length) throw new Error(key + ': text parse mismatch');
  const live = old.type === 'TEXT' ? [old.characters] : ('findAllWithCriteria' in old ? old.findAllWithCriteria({ types: ['TEXT'] }).map(t => t.characters) : []);
  if (o.check && live.length) { const a = words(live), b = words(spec.map(s => s[0])); const L = diff(a, b), N = diff(b, a); if (L.length || N.length) { report[key] = { skipped: 'live text differs from the old figure', old: old.id, onlyLive: L.slice(0, 30), onlyNew: N.slice(0, 30) }; return null; } }
  if (old.parent.children.some(c => c.name === o.name && c.visible)) { report[key] = { skipped: 'already placed' }; return null; }
  const parent = old.parent, idx = parent.children.indexOf(old);
  const node = figma.createNodeFromSvg(svg);
  parent.insertChild(idx, node);
  node.name = o.name;
  await loadAll(node);
  const q = {}; for (const s of spec) (q[s[0]] = q[s[0]] || []).push(s);
  let fixed = 0, unmatched = 0;
  for (const t of node.findAllWithCriteria({ types: ['TEXT'] })) { const s = (q[t.characters] || []).shift(); if (!s) { unmatched++; continue; } const fn = t.fontName; if (typeof fn === 'symbol' || fn.family !== s[1] || fn.style !== s[2]) { t.fontName = { family: s[1], style: s[2] }; fixed++; } }
  const W = o.width || old.width;
  if (Math.abs(node.width - W) > 0.5) node.rescale(W / node.width);
  const auto = 'layoutMode' in parent && parent.layoutMode !== 'NONE';
  if (auto) { node.layoutSizingHorizontal = 'FIXED'; node.layoutSizingVertical = 'FIXED'; if (old.layoutAlign) node.layoutAlign = old.layoutAlign; }
  else { node.x = Math.round((old.x + (old.width - node.width) / 2) * 10) / 10; node.y = Math.round((old.y + (old.height - node.height) / 2) * 10) / 10; }
  old.visible = false; old.name = '(hidden, previous version) ' + old.name;
  report[key] = { id: node.id, wh: [+node.width.toFixed(1), +node.height.toFixed(1)], oldWH: [+old.width.toFixed(1), +old.height.toFixed(1)], texts: spec.length, fontsFixed: fixed, unmatched, autoLayoutParent: auto };
  return node;
}

// 1) results cards -> FIG 5 (four charts)
await place('fig5', S.fig5, await get('36:5'), { name: 'FIG 5 · full-system results (docs/poster/fig5-results.svg)', width: 1220, check: false });
// 2) FIG 4b restyle (content unchanged; skipped if the live text was hand-edited)
await place('fig4b', S.fig4b, await get('28:2'), { name: 'FIG 4b · scheduler results (docs/poster/fig4b-scheduler-results.svg)', check: true });
// 3) S4 panel ("One deployed inference cycle" + "GPU Sharing"): tan background -> the poster's own background
const poster0 = await get('1:2');
const pf = poster0.fills.find(p => p.type === 'SOLID' && p.visible !== false);
const BG = pf ? pf.color : { r: 1, g: 1, b: 1 };
const hex = c => '#' + [c.r, c.g, c.b].map(v => Math.round(v * 255).toString(16).padStart(2, '0')).join('').toUpperCase();
const anchors = poster0.findAllWithCriteria({ types: ['TEXT'] }).filter(t => t.visible && /^(One deployed inference cycle|GPU Sharing)/.test(t.characters));
const box = n => n.absoluteBoundingBox;
const reg = anchors.map(box).reduce((r, q) => r ? { x0: Math.min(r.x0, q.x), y0: Math.min(r.y0, q.y), x1: Math.max(r.x1, q.x + q.width), y1: Math.max(r.y1, q.y + q.height) } : { x0: q.x, y0: q.y, x1: q.x + q.width, y1: q.y + q.height }, null);
const tan = c => c.r > 0.8 && c.g > 0.78 && c.b > 0.7 && c.r - c.b > 0.025 && (Math.abs(c.r - BG.r) + Math.abs(c.g - BG.g) + Math.abs(c.b - BG.b)) > 0.02;
const hits = [], images = [];
if (reg) {
  for (const n of poster0.findAll(n => 'fills' in n && n.visible && n.width >= 400 && n.height >= 60)) {
    const bb = box(n); if (!bb) continue;
    if (bb.x > reg.x1 || bb.x + bb.width < reg.x0 || bb.y > reg.y1 || bb.y + bb.height < reg.y0) continue;   // not behind the panel
    if (typeof n.fills === 'symbol') continue;
    if (n.fills.some(p => p.type === 'IMAGE' && p.visible !== false)) images.push(`${n.id} ${n.name}`);
    let ch = false; const old = [];
    const f = n.fills.map(p => { if (p.type === 'SOLID' && p.visible !== false && tan(p.color)) { ch = true; old.push(hex(p.color)); return { ...p, color: BG }; } return p; });
    if (ch) { n.fills = f; hits.push(`${n.id} ${n.type} "${n.name}" ${Math.round(bb.width)}x${Math.round(bb.height)} ${old.join(',')} -> ${hex(BG)}`); }
  }
}
report.panelBg = { posterBg: hex(BG), anchors: anchors.map(t => t.id + ' ' + t.characters.slice(0, 30)), recolored: hits, imageFillsInRegion: images };

// 4) references + acknowledgements under the gold rule
const REFS = "References. [1] MIT Han Lab. Training Reasoning Models in Simulation to Natively Use Real Robots. arXiv:2611.18562, 2026. [2] MIT Han Lab. PEAR: A Post-training Engine for Agentic Robotics. github.com/mit-han-lab/pear, 2026. [3] Thinking Machines Lab. On-Policy Distillation. thinkingmachines.ai/blog/on-policy-distillation, 2025. [4] A. Marafioti et al. SmolVLM: Redefining Small and Efficient Multimodal Models. arXiv:2504.05299, 2025. [5] B. Liu et al. LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. NeurIPS Datasets and Benchmarks, 2023. [6] S. Ross, G. Gordon, J. A. Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS, 2011. [7] K. Menda, K. Driggs-Campbell, M. J. Kochenderfer. EnsembleDAgger: A Bayesian Approach to Safe Imitation Learning. IROS, 2019. [8] E. Daxberger et al. Laplace Redux: Effortless Bayesian Deep Learning. NeurIPS, 2021. [9] F. Bickford Smith et al. Prediction-Oriented Bayesian Active Learning. AISTATS, 2023.", ACK = "Acknowledgements. We thank the MIT Han Lab for PEAR [1, 2], the 27B reasoning teacher used throughout; MIT’s Office of Research Computing and Data (ORCD) for L40S and H200 GPU time; and the MIT TinyML course staff. Students: SmolVLM2-500M and SmolVLM2-2.2B [4]. Task: LIBERO-Object [5]. On-policy distillation follows [3] and the forward-KL objective of FastOPD; on-policy labelling follows DAgger [6] and EnsembleDAgger [7]; uncertainty follows last-layer Laplace [8] and EPIG [9].";
const ack = await get('47:147'), poster = await get('1:2');
if (!ack.characters.startsWith('Acknowledgements.')) report.refs = { skipped: 'acknowledgements text was edited', start: ack.characters.slice(0, 80) };
else {
  await loadAll(ack);
  const full = REFS + '\n' + ACK, L = full.length;
  ack.characters = full;
  ack.setRangeFontName(0, L, { family: 'Source Sans 3', style: 'Regular' });
  ack.setRangeFontSize(0, L, 12.5);
  ack.setRangeLineHeight(0, L, { unit: 'PIXELS', value: 16 });
  ack.paragraphSpacing = 5;
  ack.setRangeFontName(0, 'References.'.length, { family: 'Source Sans 3', style: 'Bold' });
  const a0 = REFS.length + 1;
  ack.setRangeFontName(a0, a0 + 'Acknowledgements.'.length, { family: 'Source Sans 3', style: 'Bold' });
  ack.textAutoResize = 'HEIGHT';
  ack.name = 'References + acknowledgements';
  const bb = ack.absoluteBoundingBox, pb = poster.absoluteBoundingBox;
  report.refs = { id: ack.id, top: Math.round(bb.y - pb.y), bottom: Math.round(bb.y + bb.height - pb.y), posterH: Math.round(pb.height), w: Math.round(bb.width) };
}
// 5) cleanup: the two loose frames my earlier upload created
for (const id of ['52:2', '52:3']) { const n = await figma.getNodeByIdAsync(id); if (n && n.parent && n.parent.type === 'PAGE' && /posterbg/.test(n.name)) { n.remove(); (report.removed = report.removed || []).push(id); } }
const scope = await figma.getNodeByIdAsync('1:223'); report.scopeText = scope ? scope.characters : null;
// FIG 3 (c-e) restyle
await place('fig3', S.fig3, await get('50:2'), { name: 'FIG 3 (c–e) · handoff results (docs/poster/fig3-handoff-results.svg)', check: true });
// FIG 2 restyle: replace the single visible child of the FIG 2 slot
const slot2 = await get('15:14'); const vis = slot2.children.filter(c => c.visible);
if (vis.length !== 1) report.fig2 = { skipped: 'FIG 2 slot has ' + vis.length + ' visible children', names: vis.map(c => c.id + ' ' + c.name) };
else await place('fig2', S.fig2, vis[0], { name: 'FIG 2 · distillation results (docs/poster/fig2-distill.svg)', check: true });

    const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    figma.showUI('<pre style="font:11px monospace;white-space:pre-wrap">' + esc(JSON.stringify(report, null, 1)) + '</pre>', { width: 560, height: 460, title: 'Poster changes applied' });
    figma.notify('Poster changes applied. Report window open.');
  } catch (e) {
    figma.showUI('<pre style="font:12px monospace;color:#B23A2E;white-space:pre-wrap">FAILED, nothing to undo if it stopped before the first change:\n' + String(e && e.stack || e).replace(/</g, '&lt;') + '</pre>', { width: 560, height: 300 });
  }
})();
