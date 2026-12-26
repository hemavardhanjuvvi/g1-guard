# G1-Guard: design and first results

## Question

A learned walking policy gives no warning before it fails. Can a supervisor that sees only the
robot's sensors (1) forecast a fall early, (2) keep false alarms at a chosen rate, and (3) use the
warning to prevent the fall?

## Why this project

**Industry direction.** Google DeepMind's 2026 Gemini Robotics releases put safety benchmarks next to
capability, including whether a robot recognises that a task is beyond it. Failure detection and recovery
for learned policies is one of the busiest topics on arXiv this year.

**Closest work, and what is different here.**

| Work | Has | Lacks, relative to this project |
|---|---|---|
| [SafeFall](https://arxiv.org/abs/2511.18509) (G1, hardware) | Learned fall predictor, about 0.4 s lead | Statistical false-alarm guarantee; it softens the fall and does not prevent it |
| [Standing Tall](https://arxiv.org/abs/2506.01141) (Digit, hardware) | Lead-time prediction, hand-off to a recovery controller | Statistical guarantee; covers standing, not walking |
| [Safe-Stop](https://arxiv.org/abs/2609.02358) (G1) | Split-conformal calibration on a humanoid | Rescue of walking; it decides whether an emergency stop is feasible |
| [Feldman et al.](https://arxiv.org/abs/2501.04823) (quadcopters) | Conformal warning system with a backup controller | Legged robots |
| [Predictive Sampling](https://arxiv.org/abs/2212.00541) (MuJoCo MPC) | The planning method adapted here | A learned policy inside the rollouts, and a trigger |

Neither conformal alarms nor humanoid fall prediction is new by itself. The contribution to defend is the
combination: a per-trial false-alarm guarantee, tied to a rescue that keeps the *existing* policy in the
loop, and a measurement of how much each 100 ms of warning is worth. This comparison comes from reading
five papers, not from a systematic review. Do that review before claiming novelty to a lab.

## Method

**Trials.** The G1 walks under Unitree's pretrained policy with a random command, friction, trunk payload
and sensor noise. A horizontal push of 10 to 70 N s hits the trunk at a random gait phase. About 45% of
trials end in a fall (pelvis below 0.45 m, or tilt above 60 degrees).

**Forecaster.** A small recurrent network reads the same 47 numbers the policy reads: gyro, gravity
direction, command, joint state, last action and gait clock. It is trained to predict "falls within 2 s if
nobody intervenes". It never sees base velocity, contact forces or the push.

**Calibration.** The unit is a whole trial. For each calibration trial that did not fall, take the highest
score it reached. The alarm threshold is the ceil((n+1)(1-a))-th smallest of those peaks. For a new safe
trial from the same distribution, P(false alarm) <= a, for any forecaster and any finite n. This is an average
over calibration sets, and it makes no promise about missed falls.

**Rescue.** On an alarm, 32 candidates are simulated 0.8 s ahead, every 0.1 s. A candidate changes what the
policy is *told* (velocity command, gait clock) and adds small biases to six leg joints. The policy runs inside
every rollout, so candidates are natural variations on trained behaviour. The planner's model is
deliberately wrong: it does not know the payload, the friction, or that a push is under way.

## Results

3,000 held-out trials for forecasting; 800 of those for the closed loop, with every arm facing the same
trials. Thresholds are set for 5% false alarms. Brackets are 95% intervals.

| Alarm signal | False alarms | Falls warned at least 0.3 s ahead | Median warning |
|---|---|---|---|
| **Learned forecaster** | 6.0% [4.9, 7.3] | **95%** | 0.44 s |
| Capture point | 4.7% [3.7, 5.8] | 60% | 0.34 s |
| Tilt | 5.2% [4.1, 6.4] | 47% | 0.28 s |
| Tilt + rate | 4.9% [3.9, 6.0] | 31% | 0.24 s |

| Closed loop | Falls prevented, of 351 | Falls caused, of 449 safe trials |
|---|---|---|
| Tilt alarm + rescue | 57 (16%) | 0 |
| Capture-point alarm + rescue | 85 (24%) | 0 |
| **Learned alarm + rescue** | **151 (43%) [38, 48]** | 2 |
| Learned, 100 ms planning delay ignored | 41 (12%) | 7 |
| Learned, 100 ms delay compensated | 85 (24%) [20, 29] | 2 |
| Learned + protective crouch | 131 (37%) | 2 |
| Push known instantly (reference) | 156 (44%) | 2 |

What this supports:

1. **Warning time turns into prevented falls.** The learned alarm prevents 2.6 times as many falls as the tilt check
   and 1.8 times as many as the capture point (paired exact tests, p < 1e-9). It does about as well as being told of
   the push the instant it lands, so with instant planning the alarm is no longer what limits the rescue.
2. **Computation delay is the bottleneck for a live planner.** The 43% figure assumes instant planning. With 100 ms of
   delay it is 24% even when compensated. Ignoring the delay is worse: 12%, and 7 falls caused. The fast network in
   the next section removes this delay and reaches 48%.
3. **The protective crouch is not worth it.** It lowers head impact speed by about 0.3 m/s out of 5.4, and loses 20
   rescues by giving up too early. Reported as a negative result.
4. **A fixed threshold fails when sensors degrade.** With 4x noise, false alarms rose to 9% (learned), 10%
   (capture point) and 43% (tilt) against a 5% target. The next section addresses this.
   The heavier payload and slippery floor did not raise false alarms.

The planner samples at random, so these counts move by several percent between runs: two independent blocks of
healthy-sensor trials gave 43% (351 falls) and 38% (221 falls).

The learned forecaster's 6.0% is above 5%, but within what is expected: the guarantee holds on average over
calibration sets, and this one had about 1,100 safe trials.

## Beating the delay: a network in place of the planner

**Idea.** Plan offline, where time is free, and train a network to give the answer. It sees what the planner sees
(sensed state, the walking policy's memory, gait phase) and returns the same ten plan parameters.

1. *A stronger teacher.* Offline, the planner can afford 128 candidates in place of 32. On 300 training trials that alone
   raised falls prevented from 53 to 76 of 131.
2. *Learn from every candidate, not only the winner.* Several different steps can save the same fall, and their average
   may save none. So a cost model first learns the simulated cost of all candidates. The network is then trained to
   score well under that model while staying near the winner.
3. *Let the network drive.* The first network's own mistakes lead to states the teacher never visited. In 2,000 more
   trials the network acts and the teacher labels what it should have done. The final network trains on everything:
   about 27,000 decisions and 3.4 million simulated costs.

**Development trials** (new seeds, instant alarms as elsewhere):

| Network | Falls prevented |
|---|---|
| Copying the winner only | 61 of 259 (24%) |
| Cost model only | 92 of 259 (36%) |
| Both | 104 of 259 (40%) |
| Both, before corrections, larger set | 153 of 425 (36%) |
| Both, after corrections (**final**) | 225 of 425 (53%) |

**Test.** The network was fixed before this step. Same 800 trials as above:

| Rescue, all with the learned alarm | Could run today? | Falls prevented, of 351 | Falls caused, of 449 |
|---|---|---|---|
| Planner, 100 ms delay compensated | yes | 85 (24%) [20, 29] | 2 |
| **Fast network** | **yes** | **167 (48%) [42, 53]** | 1 |
| Fast network, answer 20 ms late | yes | 143 (41%) [36, 46] | 1 |
| Planner, instant | no | 151 (43%) [38, 48] | 2 |
| Teacher (128 candidates), instant | no | 201 (57%) [52, 63] | 1 |

- **It doubles what a real-time system can prevent** (paired exact test, p < 1e-16), for pushes at the time used in
  training. For later pushes, see the next section.
- **It matches the instant planner.** 167 against 151 is not a significant difference (p = 0.09).
- **Speed:** 0.5 ms per answer (99th percentile 1.8 ms) on one laptop core, against 340 ms for the 32-candidate planner on
  the same core. It fits inside the 20 ms control step with the walking policy.
- **Every step still counts.** One control step of extra delay costs 24 rescues (p = 0.003).
- **There is room left.** The teacher prevents 34 more falls (p < 0.001), so more rounds of correction may still help.

**Further checks**, 500 trials each. The network never saw degraded sensors in training:

| Sensors | Fast network | Planner, instant |
|---|---|---|
| Healthy, other trials | 100 of 221 (45%) | 85 of 221 (38%), p = 0.05 |
| 4x noise | 64 of 259 (25%) | 35 of 259 (14%), p < 0.001 |

## Repeated and late pushes: where it breaks

Everything above uses one push, 2.5 to 3.3 s into the walk. Here nothing is retrained: 400 new walks per condition, push
strengths as before (10 to 70 N s).

![Survival under late, paired and repeated pushes](results/repeated.png)

**One push, arriving later.**

| Push arrives | Still up: policy alone | Fast network | Network told of the push | Falls prevented | ... if told |
|---|---|---|---|---|---|
| Usual time | 54% | 76% | 77% | 49% | 51% |
| 2.5 s later | 53% | 68% | 78% | 31% | 54% |
| 5 s later | 52% | 63% | 77% | 22% | 52% |
| 10 s later | 53% | 62% | 78% | **19%** | 53% |

**The rescue generalises; the forecaster does not.** Told of the push the instant it lands, the network is as good at any
time. With the forecaster's alarm it loses more than half of its benefit (usual time against 10 s later, p < 1e-9).
The forecaster was trained only on pushes at 2.5 to 3.3 s, and it has learned *when* to expect one: later in a walk its
alarm comes later. **So the 48% above holds only for pushes at the time used in training.** The test set shared that
timing, so it could not reveal this. The planner uses the same alarm and is affected too.

**Two pushes.** Walks still up at the end:

| Time between pushes | Policy alone | 100 ms planner | Fast network |
|---|---|---|---|
| 0.3 s | 32% | 37% | 46% |
| 0.6 s | 30% | 35% | 43% |
| 1 s | 30% | 36% | 46% |
| 2 s | 32% | 40% | 49% |
| 4 s | 32% | 39% | 51% |

The network beats the planner at every gap (paired exact tests, p < 1e-5). Close pushes do combine: of walks where the
network survives either push alone, 36% fall when both come within 0.6 s, against 13% at 4 s.

**Six pushes, one every 2.5 s.** The network is still up after all six in 21 of 400 walks (5%), against 12 with the planner
(p = 0.06) and 8 with the policy alone. It survives the first push 78% of the time and later ones about 60%.
In a second set of 400 walks, being told of each push raised survival of all six from 6% to 20%. So the late alarm explains
much of the loss, but not all.

**False alarms over time are not a problem.** In 125 simulated minutes of walking without pushes (400 walks) there were no
needless rescues and no falls.

**A fix that did not work.** On development walks, restarting the forecaster's memory after each rescue changed nothing.
Always reading a copy whose memory is about 2.5 s old helped late pushes by 4 to 5 points, but cost 4 points at the usual
time and did not help pairs. The forecaster needs training on pushes at any time, which is the next section.

## An alarm for any time

**Cause.** The forecaster was trained to answer "will it fall within 2 s?". A fall typically comes 0.6 s after the push, so
about two thirds of the steps where the right answer is yes come *before* the push, when nothing can be seen yet. The
only way to get those right is to guess when a push is due.

**Change.** The rescue network stays as it is. The forecaster is retrained:

1. *Walks.* 9,000 new ones with none to four pushes, at any time from 1.2 to 13.2 s. In a third of them the rescue network
   helps until shortly before the last push, so the alarm also learns what a robot looks like after a rescue.
2. *Labels.* "Yes" now starts at the push that causes the fall.
3. *Choice and threshold.* Four variants, compared on 1,200 separate walks. The threshold comes from 1,348 other safe walks.

**Test.** Written and committed before the alarm was trained, then run once: 400 new walks per condition. Three points were
fixed in advance:

| Fixed in advance | Result |
|---|---|
| Does it save more walks when the push comes 10 s later? | **Yes.** 80 of 173 falls prevented (46%) against 35 (20%), p < 1e-10 |
| Is it no worse at the usual time? | **No, it is slightly worse.** 87 of 182 against 98 (p = 0.08). The first test's 800 walks agree: 145 of 351 against 167 (p = 0.02). Together 44% against 50%, p = 0.003 |
| Do false alarms with one push stay within 5%? | **Yes.** 43 of 891 (4.8%) [3.5, 6.4] |

Falls prevented by the same rescue network:

| Pushes | Original alarm | **Retrained alarm** | Told of every push |
|---|---|---|---|
| One, usual time | 54% | 48% | 53% |
| One, 2.5 s later | 29% | **48%** | 56% |
| One, 5 s later | 23% | **43%** | 58% |
| One, 10 s later | 20% | **46%** | 56% |
| Two, 0.3 s apart | 23% | 23% | 32% |
| Two, 1 s apart | 21% | **29%** | 41% |
| Two, 2.5 s apart | 26% | **40%** | 47% |
| Six, one every 2.5 s | 4% | **11%** | 21% |

![Original and retrained alarm for pushes at any time](results/anytime.png)

- **The timing shortcut is gone.** 92 to 93% of falls are warned at least 0.3 s ahead at every time tested. The original
  alarm drops from 97% to 54%.
- **The cost at the usual time comes from a few long waits.** The new alarm is earlier in 307 of 533 falls, but in 53 it
  is at least 0.12 s later. The original alarm saves 46 of those 53, the new one 23. Expecting a push at the right moment
  probably helped the original here.
- **Close pushes are still hard.** With 0.3 s between them there is no gain. After two pushes both alarms exceed the 5%
  target (9 to 19%), because the threshold is set on walks with one push.
- **Needless rescues did little harm.** There were none in 125 minutes without pushes. The new alarm caused no fall in 891
  safe walks with one push, and 3 in 110 with two pushes 0.3 s apart (the original: 2).

**Where the new alarm fails.** Conditions neither alarm was trained on, 150 development walks each. False alarms in safe
walks, and falls that the rescue then caused:

| Condition | Original alarm | New alarm | Falls caused, new alarm |
|---|---|---|---|
| As in training | 5 of 73 (7%) | 2 of 73 (3%) | 0 |
| All sensors at 4x noise | 4 of 68 (6%) | **66 of 68 (97%)** | 3 |
| Very short push (0.02 s) | 23 of 69 (33%) | **51 of 69 (74%)** | 1 |
| Push 0.35 m higher up | 16 of 32 (50%) | 18 of 32 (56%) | 1 |

With noisy sensors it usually sounds before any push. It probably reacts to the size of a sudden jolt: a short push of
the same strength is a sharper jolt, and noise looks like many small ones.

**Which one to use.** The new alarm if pushes can come at any time and the sensors are healthy. The original if the sensors
may be noisy. The next section tries to get both from one alarm.

## One alarm for noisy sensors and varied pushes

**Method.** The same network and recipe as the any-time alarm, trained on 10,000 new walks with sensor noise up to 5 times
normal (some starting mid-walk), pushes of 0.02 to 0.6 s, and push heights from 0.2 m below to 0.4 m above the usual point.
Conformal thresholds were fitted separately for four conditions, 1,500 walks each, and the largest one is used. The test and
its three criteria were committed before training, and it was run once: 400 new walks per condition, fast rescue network.

| Condition | False alarms, safe walks: original | any-time | robust | Falls prevented: original | any-time | robust |
|---|---|---|---|---|---|---|
| Usual | 1.7% | 3.9% | **0.4%** | 33% | **45%** | 25% |
| Noise x4 | 8.9% | 99.5% | **0.5%** | 19% | **46%** | 16% |
| Push of 0.02 s | 3.6% | 66% | **0.9%** | 32% | **55%** | 27% |
| Push 0.35 m higher | 20% | 53% | **4.3%** | 10% | **15%** | 7% |
| Long push (not calibrated) | 1.9% | 0.8% | **0.4%** | 20% | **31%** | 30% |
| Noise x3 (not calibrated) | 1.8% | 77% | **0.0%** | 22% | **52%** | 20% |
| Noise x4, no push, 13 s | 2.3% | 100% | **0.3%** | (1 fall) | | |

1. *False alarms at most 5% in each calibrated condition:* **met**, 0.4% to 4.3%. For high pushes only 117 walks were
   safe, and the 95% interval reaches 9.7%.
2. *Survival with usual pushes not worse than the any-time alarm:* **not met**. 25% of falls prevented against 45%
   (10 walks better, 44 worse, p < 0.001).
3. *Survival with noisy sensors better than the original:* **not met**. 16% against 19% (14 better, 18 worse, p = 0.60).

**What it means.** The false alarms are fixed; the rescues are not. One threshold has to cover high pushes, which need 4.75
where usual pushes need 3.08. Everywhere else the alarm is therefore stricter than necessary and warns later. On the
development walks its median delay with usual pushes was 0.24 s, and 0.14 s with a threshold for that condition alone, so
the threshold explains much of the loss but not all of it (any-time alarm: 0.10 s).

**Which one to use after this test.** It depended on what a false alarm costs. The next section changes the second answer.

- *It only triggers this rescue:* the any-time alarm. It prevented the most falls in all six pushed conditions, noise
  included, and its needless rescues caused at most 5 falls among the 222 safe walks of a condition. With noisy sensors it
  is no longer a warning, though: it sounds almost always, so the robot is in effect rescuing all the time.
- *It stops the robot or calls a person:* the robust alarm, the only one that stayed at or below 5% in every condition.

## Switching alarms when the sensors get noisy

**Method.** The noise monitor picks the alarm. While all four noise channels measure below 1.35 times normal, the any-time
forecaster decides. Otherwise, and until the noise is known, the average of the three networks trained on noisy sensors decides,
with a threshold that follows the noise. No network was retrained. The offsets and the one threshold come from calibration walks at
normal noise, x1.5, x2 and x4 (1,500 each).

**What did not help.** Following the noise with the threshold of the robust alarm alone changed little on the development walks: at
the same 5% guarantee, a constant threshold warned of as many falls. Its earlier warnings came from no longer guaranteeing
anything for brief and high pushes. Those happen with healthy sensors, so a noise estimate cannot tell them apart.

**Test.** Four criteria committed beforehand, run once: 400 new walks per condition, fast rescue network.

| Condition | False alarms, safe walks: original | any-time | robust | switch | Falls prevented: original | any-time | robust | switch |
|---|---|---|---|---|---|---|---|---|
| Usual | 3.6% | 4.9% | 2.2% | **4.9%** | 26% | 42% | 19% | **42%** |
| Noise x1.5 | 2.2% | 6.7% | 0.9% | **3.1%** | 27% | 46% | 19% | **36%** |
| Noise x2 | 1.8% | 15% | 0.5% | **2.8%** | 25% | 47% | 20% | **36%** |
| Noise x4 | 14% | 99.5% | 3.9% | **4.9%** | 24% | 48% | 16% | **25%** |
| *Not calibrated:* x4 from mid-walk | 12% | 95% | 2.4% | **36%** | 23% | 51% | 13% | **28%** |
| Push of 0.02 s | 4.7% | 68% | 1.4% | **67%** | 32% | 43% | 21% | **42%** |
| Push 0.35 m higher | 19% | 44% | 1.0% | **42%** | 13% | 14% | 8% | **14%** |

1. *False alarms at most 5% in each calibrated condition:* **met**, 2.8% to 4.9%. The 95% intervals reach 8.9%.
2. *Usual conditions: survival not worse than the any-time alarm:* **met** (3 walks better, 2 worse).
3. *Better than the robust alarm, usual and noise x4:* **met** (46 better, 7 worse, p < 0.001; and 19 to 4, p = 0.003).
4. *Noise x4: better than the original alarm:* **not met** (23 to 22, p = 1.0). It prevents as many falls with 4.9% false alarms
   instead of 14%.

**Which one to use now.**

- *A false alarm is costly:* the switch, if pushes are of the usual kind and noise does not start suddenly. If very short or high
  pushes, or sudden sensor faults, must not cause false alarms, the robust alarm; it is later but held in all seven conditions.
- *It only triggers this rescue:* still the any-time alarm, which prevented the most falls under noise, at the price of 9 falls
  caused in 205 safe walks at noise x4 (the switch: 1).

## Noticing sudden noise in one step

**Problem.** The noise monitor takes two half-second medians, so it needs about half a second to notice new noise. Most of the
switch's false alarms came within 0.4 s of the noise starting, while the any-time forecaster was still in charge.

**Method.** A second check looks at the current control step only: does gravity turn as the gyro says, and do the joint angles move
as the joint speeds say? If either contradiction exceeds 2.3 times its normal size, the forecasters trained on noise take over at
once. A push hardly triggers it, because it moves both sides together. The networks and offsets are unchanged. Calibration
added a fifth condition, noise x4 that starts during the walk; the threshold stayed the same (0.19), set by noise x2.

**Test.** Three criteria committed beforehand, run once: 400 new walks per condition, fast rescue network.

| Condition | False alarms, safe walks: original | any-time | switch | with quick check | Falls prevented: original | any-time | switch | with quick check |
|---|---|---|---|---|---|---|---|---|
| Usual | 4.1% | 6.8% | 5.9% | **5.4%** | 27% | 48% | 46% | **46%** |
| Noise x1.5 | 2.7% | 8.1% | 3.2% | **3.2%** | 26% | 43% | 39% | **39%** |
| Noise x2 | 2.7% | 16% | 3.6% | **3.6%** | 23% | 47% | 37% | **37%** |
| Noise x4 | 9.5% | 100% | 5.2% | **5.2%** | 19% | 43% | 26% | **26%** |
| Sudden x4 | 8.0% | 97% | 33% | **5.7%** | 28% | 45% | 30% | **30%** |
| *Not calibrated:* sudden x2 | 2.3% | 16% | 3.2% | **2.7%** | 27% | 48% | 39% | **39%** |
| Sudden x4, IMU only | 8.4% | 96% | 26% | **9.8%** | 24% | 47% | 31% | **30%** |
| Sudden x4, joint sensors only | 3.6% | 13% | 5.9% | **5.0%** | 24% | 48% | 43% | **42%** |

1. *False alarms at most 5% in each calibrated condition:* **not met** as written: 5.4%, 3.2%, 3.6%, 5.2% and 5.7%. All five
   intervals include 5% (the widest reaches 9.7%). The guarantee is an average over calibration sets and new walks, and a sample
   of about 215 safe walks lands above 5% often even when it holds, so the criterion was too strict for this sample size.
   I should have allowed for that beforehand and did not, so it stands as a miss.
2. *Sudden x4: survival better than without the quick check:* **not met** (10 walks better, 5 worse, p = 0.30).
3. *Usual: survival not worse than without it:* **met** (3 better, 3 worse).

**What it means.** The quick check removes false alarms, from 33% to 5.7% with sudden noise, and warns of 78% of falls 0.3 s ahead
instead of 61%. It does not save more robots: the needless rescues it avoids were nearly harmless, though they caused 4 falls and
it caused none. Noise in the IMU alone still gives 9.8%, above the 4.8% seen on development walks.

**Which one to use now.** Where the previous section says the switch, use it with the quick check (`load_switch(results,
"switch_sudden.json")`): it was no worse in any condition tested. The other advice there is unchanged.

## Short and high pushes

**Problem.** With healthy sensors the switch relies on the any-time forecaster, trained on pushes of one length and height. Very
short pushes gave false alarms in 67% of safe walks and high ones in 42%.

**Method.** Three forecasters were retrained on 12,000 walks with varied push length and height; their mean replaces the any-time
forecaster. On development walks that was not enough: right after a very short push the robot moves as if a longer push were still
going on, so the score jumps and then settles. The score must therefore stay high for a few control steps before it counts. High
pushes need a much stricter threshold, so two versions were frozen:

- *Early* (3 steps, 0.06 s): calibrated on usual pushes, all noise conditions and short pushes, but not on high pushes.
- *Strict* (2 steps, 0.04 s): calibrated on high pushes too.

**Test.** Four criteria committed beforehand, run once: 400 new walks per condition, fast rescue network. "Current" is the switch
with the quick check, "robust" the most cautious alarm.

| Condition | False alarms, safe walks: robust | current | early | strict | Falls prevented: robust | current | early | strict |
|---|---|---|---|---|---|---|---|---|
| Usual | 0.9% | 3.1% | **2.2%** | **1.3%** | 24% | 46% | **38%** | **32%** |
| Noise x1.5 | 2.6% | 6.6% | **6.6%** | **6.1%** | 20% | 37% | **37%** | **34%** |
| Noise x2 | 1.8% | 5.3% | **5.3%** | **4.8%** | 16% | 34% | **35%** | **33%** |
| Noise x4 | 1.9% | 3.4% | **3.4%** | **3.4%** | 17% | 26% | **26%** | **22%** |
| Sudden x4 | 1.4% | 5.3% | **4.3%** | **3.8%** | 19% | 31% | **28%** | **25%** |
| Short pushes | 0.5% | 68% | **2.7%** | **0.5%** | 25% | 43% | **36%** | **28%** |
| High pushes | 8.4% | 53% | **18%** (not calibrated) | **8.4%** | 7% | 13% | **10%** | **8%** |
| *Not calibrated:* long pushes | 0.4% | 0.4% | **0.0%** | **0.0%** | 24% | 29% | **33%** | **26%** |

1. *No calibrated condition significantly above 5% false alarms:* **met**, but weakly for the strict version with high pushes:
   10 of 119 safe walks (8.4%, interval 4.1% to 14.9%, p = 0.08). So few high-push walks are safe that this does not show the rate
   is at most 5%, and development walks also gave 8.1%. Do not rely on 5% there.
2. *Fewer false alarms than the current switch:* **met**, with short pushes for both versions and with high pushes for the strict
   one (all p < 0.001).
3. *Usual: strict prevents more falls than the robust alarm:* **met** (23 walks better, 9 worse, p = 0.02).
4. *Usual: early survives no less than the current switch:* **not met** (8 better, 23 worse, p = 0.01).

**What it means.** The false alarms with short pushes are gone, and early still prevents 36% of falls there. The price is paid with
usual pushes: 38% of falls prevented instead of 46%, because the alarm comes later. Needless rescues are nearly harmless in this
simulator, so the current switch still keeps the most robots standing in most conditions. High pushes remain hard for every alarm:
at most 13% of those falls are prevented.

**Which one to use now.**
- A false alarm costs little, or pushes are the usual kind: the current switch (`switch_sudden.json`).
- A false alarm costs something and short pushes can happen: early (`load_switch(results, "switch_early.json")`).
- High pushes can happen too: strict (`"switch_strict.json"`). It was not measurably better than the robust alarm with short or high
  pushes, but it was in every other calibrated condition.

## Start at once, cancel if it settles

**Problem.** Every earlier alarm had to choose: early warnings with false alarms, or few false alarms and late rescues. But starting
a rescue costs almost nothing in this simulator. What is costly is acting on a false alarm: stopping the robot, calling a person.

**Method.** Two stages. A *tentative* rescue starts when the current switch comes within 3 units of alarming, much earlier than
before. The early switch of the previous section must *confirm* it. Without confirmation it is cancelled after 5 quiet steps
(0.1 s) or 25 steps (0.5 s) at most, and the walk goes on. No network was retrained.

**Calibration.** A tentative rescue changes the motion, so thresholds from unaided walks no longer apply. But a walk is identical up
to its first confirmation whatever the confirmation threshold is. So the calibration walks ran with tentative rescues and no
confirmation at all, and the peak confirmation score of the unaided-safe ones gives the usual conformal threshold: about 740 to 820
safe walks in each of six conditions, largest threshold taken (0.42, set by noise x4). The guarantee covers confirmed rescues on
walks that are safe unaided, not tentative ones.

**Choice.** Of nine designs on development walks, a larger margin prevented more falls up to 3 units, and no more at 4.

**Test.** Four criteria committed beforehand, run once: 400 new walks per condition, fast rescue network. A false alarm is a
confirmed rescue on a walk that is safe unaided; for the other two, every rescue is confirmed.

| Condition | False alarms: current | early | **cancel** | Falls prevented: current | early | **cancel** | Safe walks with a tentative start | Needless help per safe walk |
|---|---|---|---|---|---|---|---|---|
| Usual | 4.0% | 3.5% | **1.8%** | 46% | 46% | **57%** | 32% | 0.08 s |
| Noise x1.5 | 3.5% | 3.5% | **4.4%** | 45% | 44% | **58%** | 49% | 0.15 s |
| Noise x2 | 4.9% | 4.9% | **4.0%** | 38% | 37% | **55%** | 50% | 0.13 s |
| Noise x4 | 3.0% | 3.0% | **3.4%** | 28% | 29% | **50%** | 63% | 0.17 s |
| Sudden x4 | 2.9% | 1.9% | **2.4%** | 31% | 30% | **49%** | 63% | 0.16 s |
| Short pushes | 63% | 4.7% | **3.8%** | 49% | 37% | **53%** | 83% | 0.19 s |
| *Not calibrated:* high pushes | 43% | 13% | **16%** | 11% | 12% | **14%** | 78% | 0.33 s |

1. *No calibrated condition significantly above 5% confirmed false alarms:* **met** (1.8% to 4.4%, all measured rates below 5%).
2. *Usual: more walks survive than with the current switch:* **met** (28 better, 10 worse, p = 0.005).
3. *Short pushes: fewer false alarms than the current switch* **met** (p < 0.001), *and survival not worse* **met** (10 better,
   4 worse, p = 0.18).
4. *No condition with worse survival than the current switch:* **met**. It was significantly better in all but short pushes.

**What it means.** The gain is largest with noisy sensors, where alarms had to be cautious: 50% of falls prevented instead of 28% at
4 times the noise. The price is many small corrections nobody needed, in 32% to 83% of safe walks. They caused 13 falls in about
1,400 safe walks over the seven conditions, the current switch 6. On hardware such corrections may cost more than here, and that has
not been tested. Cancelling was not compared with the same early start without cancelling, so the test does not say that cancelling itself
saves robots, only that the whole scheme does so with few confirmed alarms. High pushes remain unsolved.

**Which one to use now.** This one (`load_two_stage(results)`, passed to `run_supervised(tentative=...)`), unless brief
unneeded corrections are unacceptable. Then the advice of the previous section holds.

## Keeping the guarantee when sensors degrade

**Idea.** The robot can measure its own sensor noise without ground truth, because its signals over-determine its
motion: gravity must rotate as the gyro says, and joint angles must integrate joint speeds. What does not add up is
noise. The alarm threshold then follows that estimate. The original forecaster and the rescue planner are unchanged; the
retrained forecaster of the previous section has not been combined with this.

1. *Noise monitor.* Four channels (gravity, gyro, joint angle, joint speed), using only past samples. Two half-second
   medians in a row, so that a push is not mistaken for a bad sensor.
2. *Threshold shift.* On separate safe trials with random sensor faults, find the 95th percentile of peak score among
   trials with similar noise. Subtract it from the live score.
3. *Calibration.* Split conformal on six conditions, 1,500 new trials each, keeping the **largest** of the six
   thresholds. This gives P(false alarm) <= 5% in *each* of the six conditions, not only averaged over them.
4. *Trust flag.* If noise exceeds anything calibrated, or a sensor drops out, the alarm keeps running but reports that
   the guarantee no longer applies.

**Results.** 2,000 fresh trials per condition. "Warned" is the share of falls whose first alarm came after the push and
at least 0.3 s before the fall. "Stricter" is the obvious alternative: one fixed threshold raised until all six
calibrated conditions pass.

| Condition | False alarms: original | stricter | **adaptive** | Warned: original | stricter | **adaptive** |
|---|---|---|---|---|---|---|
| Healthy | 5.9% | 1.9% | 3.1% | 94% | 74% | 84% |
| All sensors 2x noise | 6.2% | 2.4% | 3.3% | 88% | 68% | 80% |
| All 4x | 8.3% | 3.2% | 2.5% | 61% | 50% | 47% |
| IMU 4x | 8.8% | 3.7% | 4.7% | 63% | 51% | 57% |
| Joint encoders 4x | 3.1% | 1.1% | 1.8% | 73% | 54% | 65% |
| All 4x, starting mid-walk | 13.7% | 4.5% | 4.7% | 80% | 65% | 68% |
| All 3x * | 4.4% | 2.0% | 2.4% | 64% | 50% | 55% |
| Gyro 4x * | 5.7% | 2.0% | 3.0% | 71% | 56% | 63% |
| All 3x, starting mid-walk * | 7.4% | 2.1% | 3.0% | 86% | 68% | 75% |
| IMU off level by 4 degrees * | 3.2% | 1.3% | 1.7% | 60% | 46% | 51% |
| All 6x * (flagged) | 73.1% | 50.9% | 33.8% | 39% | 51% | 51% |

\* not used in calibration

![False alarms and useful warnings under sensor faults](results/sensor_faults.png)

- **The target holds** in all six calibrated conditions and in four of the five that were not calibrated. The highest
  rate is 4.7%. The original threshold reached 13.7%.
- **Adapting beats being stricter** in 9 of those 10 conditions (paired exact tests, p < 0.001). It is
  slightly worse with all sensors at 4x (47% against 50%).
- **It costs warnings.** With healthy sensors, 84% of falls are warned in time instead of 94%. Noise also destroys
  information that no threshold can bring back.
- **At 6x noise the guarantee fails** (34% false alarms), and the trust flag was raised in every safe trial.

**Effect on rescue.** 500 trials each, instant planning:

| | Falls prevented, healthy | Needless rescues, healthy | Falls prevented, 4x noise | Needless rescues, 4x noise |
|---|---|---|---|---|
| Original threshold | 85 of 221 | 10 of 279 | 35 of 259 | 21 of 241 (9%) |
| Stricter threshold | 56 of 221 | 2 of 279 | 19 of 259 | 11 of 241 (5%) |
| **Adaptive threshold** | 72 of 221 | 3 of 279 | 13 of 259 | 7 of 241 (3%) |

**Which one to use.** A needless rescue is nearly harmless here: at most 2 falls caused in 241 noisy safe trials. So if
the alarm only triggers this rescue, the original threshold prevents more falls, clearly so under noise
(35 against 13, p < 0.001). These runs use the planner, not the fast network. The adaptive threshold is for alarms that are expensive when wrong: stopping the robot,
calling a person, or any claim that needs a false-alarm rate to stand behind.

**How it was developed.** A first version, a linear shift, met the target but wasted warnings by overshooting. It had
been judged on a test set, so that set became development data, and the table above uses new trials generated after
the final method was fixed.

## Corrections

An earlier version of this document reported 30% of falls prevented (13% with delay compensation) for the learned
alarm. The supervisor did not call the alarm during the first second, so the forecaster's memory started cold and the
alarm differed from the one evaluated offline. Now both agree step by step, and a test checks it. In the same pass the
planner's random stream was made independent of the scenario's. All closed-loop numbers here are from after both fixes.

## Limits

- Sensor faults are Gaussian noise and one constant tilt error. A frozen sensor looks unusually *quiet*, which the
  trust flag does not catch.
- The fast network copies a planner that knows only this simulator, and it was trained on pushes like those in the test.
  It has no safety check of its own on an unfamiliar state.
- Simulation only, one robot, one walking policy, flat ground, pushes to the trunk only.
- No alarm here is good at everything: the original is late for pushes later in a walk, the any-time alarm gives false
  alarms with noisy sensors and unusual pushes, and the robust alarm keeps false alarms low but prevents fewer falls. The switch
  joins the last two, but gives false alarms in about 1 safe walk in 10 when the IMU alone suddenly becomes noisy, and in most
  safe walks with very short or high pushes. The early and strict versions fix that for short pushes, but prevent fewer falls with
  usual ones. With high pushes even the strict one gives 8.4%, and few falls are prevented.
- The cancellable rescue avoids most of that choice, but it makes brief corrections in 32% to 83% of safe walks. They are cheap in
  this simulator; on a real robot nobody knows yet. With high pushes 16% of safe walks get a confirmed false alarm.
- The arms are rigid in this model, so arm swing and bracing, which matter for real falls, are absent.
- Impact numbers depend on MuJoCo's contact model. Use them for comparison only.
- The rescue planner uses base height and velocity, with simulated estimator noise. On hardware, estimation is
  worst during a fall.
- The crouch pose and planner settings were tuned by hand on separate development seeds.

## Next steps, in order

1. **High pushes.** At most 14% of these falls are prevented, whatever the alarm, so the rescue is the bottleneck there. Train the
   rescue network on them.
2. **Close the gap to the teacher** (48% against 57%, original alarm, pushes at 3 s): more rounds of correction, then fine-tuning directly on
   whether the robot stays up.
3. **Get information back from noisy sensors.** Training on noisy data was not enough. Next: give the forecaster the noise
   estimate as an input.
4. **Widen the test.** 29-joint G1 with arms, uneven ground, a second walking policy.
5. **Link to human balance.** Compare the planner's chosen foot placements with human reactive stepping. This
   connects directly to the walking and foot-placement research, and few robotics groups could do it.
6. **Hardware**, with a lab that has a G1. The forecaster needs only signals the robot already has.
