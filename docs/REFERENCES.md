# References and positioning (IGEN emergent-affect line)

Kept current with every design decision (ADR-E01…). Each entry says what we take from it.
**†** = located and checked against the publisher / arXiv / PubMed record on 2026-09-27. Unmarked entries are
standard references cited from memory — verify volume and page numbers before any submission.

## 1. The paradigm, in one paragraph

**Affective developmental RL.** A mortal, embodied learner (skin, pain as lost capacity, death) is *born with
nothing but its body*, is *raised* by a caregiver who can only hear it — never see its body — and who tends
its body at a cost that rises as the child grows, and then *grows up to become the next caregiver*. Nothing
emotional or intelligent is designed in or copied across generations. We ask what emerges — an affective
state that carries the body's needs and the world's hidden structure, honest distress, weaning, belief about
what the world does, adaptation when the world changes — and we test every claim against plain RL at equal
experience, with weights frozen, against criteria written down before the runs.

## 2. What is new against the closest work

| closest work | what it has | what it lacks that IGEN has |
|---|---|---|
| Yoshida & Man 2025, *Homeostatic Coupling for Prosocial Behavior* | homeostatic RL agents; reading a partner's emotional displays; helping emerges under coupling | a *developing* child and a caregiver; care cost rising with age (weaning); a learned costly call; generations in which the child becomes the parent; emergence of intelligence (world belief, adaptation) tested vs plain RL |
| Tsubamoto & Horii 2026, parent–infant homeostatic co-regulation (collective predictive coding) | caregiver–infant dyad; co-regulation of infant physiology; representational alignment | RL; a body that can be damaged or die; generations; emergent affect |
| Hiolle, Lewis & Cañamero 2014, arousal regulation in a robot infant | a "baby" robot that solicits a caregiver when aroused; exploration scaffolded by responsiveness | the arousal variable and the help-request are hand-designed; ours are learned (z, call) and must emerge; no generations; no mortality |
| Yoshida et al. 2024, Embodied Neural Homeostat; Horibe & Yoshida 2024, mortal agents | homeostatic RL; integrated behaviour and implicit world models emerge from self-maintenance | no caregiver or development; no affect channel under test; no generations |
| Man & Damasio 2019, feeling machines | the manifesto: homeostasis and vulnerability as the root of feeling in machines | an implementation with a developmental/social origin of feeling |
| Foerster et al. 2016; Lazaridou et al. 2017 (emergent communication) | protocols emerge between RL agents | the message is about the sender's *own body* (need), it is costly, and the listener *acts on the sender's body* |
| Ndousse et al. 2021 (emergent social learning) | agents learn from experts in the environment | a caregiver that regulates the learner, not a demonstrator; developmental timing |
| Matiisen et al. 2017/2020 (teacher–student curriculum); Dennis et al. 2020 (PAIRED) | a teacher shapes a student's tasks, credited by learning progress / regret | the teacher reads only the student's *affect*; it can act on the student's body; the student later becomes the teacher |
| GR00T N1 (NVIDIA 2025); Helix (Figure AI 2025): dual-system robot models | a slow vision–language "System 2" above a fast action "System 1" | a split by *function*, not speed: memory of what things do to the body beside an emerging affective state, each reaching action and each changing the other (ADR-E46) |
| Blundell et al. 2016 (MFEC); Pritzel et al. 2017 (NEC): episodic control | a one-shot memory of returns beside a slow learner | memory of what things do *to the body* (not of returns); change detection with emotion telling memory when to doubt itself; tested with frozen weights against plain RL |
| Nassar et al. 2010/2012; Behrens et al. 2007: Bayesian learning-rate adaptation in humans | the optimal rate for a changing world; volatility tracking | the change rate is read from an *emerging* affective state and fitted to the memory's own surprises, inside an embodied RL agent |

**Honest scope (corrected 2026-09-30).** In the current core (ADR-E44) the caregiver is a separate learner with an
innate prior; the grown child does NOT yet become the caregiver, and co-regulation results so far hold only when the
caregiver keeps responding (OBS 5.38). The table above describes the design goal; the evidence is in OBS.
**Honest scope.** Each ingredient has precedent; the claim is the synthesis and its specific mechanisms
(costly learned call + age-rising care cost; affect bottleneck through which alone the body reaches action;
body-grounded beliefs; born-fresh generations with the grown child as caregiver; a frozen-weight emergence
battery against plain RL). Evidence status is in `docs/OBS.md`; as of 2026-09-27 the co-regulation results are
single-seed and local.

## 3. Bibliography

### Neuroscience and psychology of emotion and its development
- †Atzil S., Gao W., Fradkin I., Barrett L.F. (2018). Growing a social brain. *Nature Human Behaviour* 2, 624–636. — Caregivers regulate the infant's allostasis; emotion and sociality are wired around that regulation. **Basis of ADR-E42.**
- †Feldman R. (2012). Bio-behavioral synchrony: a model for integrating biological and microsocial behavioral processes in the study of parenting. *Parenting: Science and Practice* 12, 154–164. — Co-regulation precedes and builds self-regulation. **Basis of the weaning / internalisation test (E4).**
- †Sorce J.F., Emde R.N., Campos J.J., Klinnert M.D. (1985). Maternal emotional signaling: its effect on the visual cliff behavior of 1-year-olds. *Developmental Psychology* 21(1), 195–200. — Infants use the caregiver's emotional expression to decide what an ambiguous situation means. **Basis of ADR-E43 (social referencing).**
- Feinman S. (1982). Social referencing in infancy. *Merrill-Palmer Quarterly* 28, 445–470.
- †Bornstein M.H., Putnick D.L., et al. (2017). Neurobiology of culturally common maternal responses to infant cry. *PNAS* 114(45), E9465–E9473. — Culturally common, neurally grounded responsiveness to crying. **Basis of the caregiver's innate prior (OBS 5.29).**
- †Seth A.K. (2013). Interoceptive inference, emotion, and the embodied self. *Trends in Cognitive Sciences* 17(11), 565–573. — Emotion as inference about interoceptive causes. **Why interoception reaches action only through z (ADR-E19).**
- Barrett L.F. (2017). The theory of constructed emotion: an active inference account of interoception and categorization. *Social Cognitive and Affective Neuroscience* 12(1), 1–23. — Emotions are constructed, not innate modules. **Why nothing emotional is designed in (ADR-E02).**
- Damasio A. (1994). *Descartes' Error: Emotion, Reason, and the Human Brain.* Putnam. — Somatic markers: body states bias decisions.
- †Bechara A., Damasio H., Tranel D., Damasio A.R. (1997). Deciding advantageously before knowing the advantageous strategy. *Science* 275, 1293–1295. — Anticipatory skin-conductance responses (gut feelings) develop before explicit knowledge and guide choices; without them, knowledge is insufficient. **Basis of ADR-E45 (the developed gut feeling).**
- Sterling P. (2012). Allostasis: a model of predictive regulation. *Physiology & Behavior* 106(1), 5–15.
- Garcia J., Koelling R.A. (1966). Relation of cue to consequence in avoidance learning. *Psychonomic Science* 4, 123–124. — Aversion learned from a single pairing. **Why the one-contact memory must believe its first contact fully (math/13 §2b).**

### Emotion and memory in parallel (ADR-E46; † = checked 2026-10-01 against PubMed / arXiv / publisher)
- †Bechara A., Tranel D., Damasio H., Adolphs R., Rockland C., Damasio A.R. (1995). Double dissociation of conditioning and declarative knowledge relative to the amygdala and hippocampus in humans. *Science* 269(5227), 1115–1118. doi:10.1126/science.7652558 — The amygdala patient learned the facts but showed no conditioned skin-conductance response; the (one) hippocampal patient showed the reverse; a patient with both lesions showed neither. **The double dissociation P3 tests in an agent.**
- †McGaugh J.L. (2004). The amygdala modulates the consolidation of memories of emotionally arousing experiences. *Annual Review of Neuroscience* 27, 1–28. doi:10.1146/annurev.neuro.27.070203.144157 — The basolateral amygdala modulates storage elsewhere (stress hormones, noradrenaline). **Emotion → memory.**
- †Phelps E.A. (2004). Human emotion and memory: interactions of the amygdala and hippocampal complex. *Current Opinion in Neurobiology* 14(2), 198–202. doi:10.1016/j.conb.2004.03.015 — Independent systems that interact both ways.
- †LeDoux J.E. (2000). Emotion circuits in the brain. *Annual Review of Neuroscience* 23, 155–184. doi:10.1146/annurev.neuro.23.1.155
- †McClelland J.L., McNaughton B.L., O'Reilly R.C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review* 102(3), 419–457. doi:10.1037/0033-295X.102.3.419 — A fast memory beside slow learning, which it also trains by replay.
- †Kumaran D., Hassabis D., McClelland J.L. (2016). What learning systems do intelligent agents need? Complementary learning systems theory updated. *Trends in Cognitive Sciences* 20(7), 512–534. doi:10.1016/j.tics.2016.05.004
- †Lengyel M., Dayan P. (2007). Hippocampal contributions to control: the third way. *NeurIPS* 20, 889–896. — Episodic control as a controller of its own, most useful early in learning.
- †Blundell C., Uria B., Pritzel A., et al. (2016). Model-free episodic control. arXiv:1606.04460; †Pritzel A., Uria B., Srinivasan S., et al. (2017). Neural episodic control. *ICML*, PMLR 70, 2827–2836. — One-shot episodic memory in deep RL (MFEC is unsuited to stochastic worlds, by its authors).
- †Nassar M.R., Wilson R.C., Heasly B., Gold J.I. (2010). An approximately Bayesian delta-rule model explains the dynamics of belief updating in a changing environment. *Journal of Neuroscience* 30(37), 12366–12378. doi:10.1523/JNEUROSCI.0822-10.2010; †Nassar M.R., et al. (2012). *Nature Neuroscience* 15(7), 1040–1046. doi:10.1038/nn.3130 — Learning rate = change-point probability + (1 − CPP) × relative uncertainty (2012, Eq. 4), followed approximately by humans. **The memory rule.**
- †Adams R.P., MacKay D.J.C. (2007). Bayesian online changepoint detection. arXiv:0710.3742.
- †Behrens T.E.J., Woolrich M.W., Walton M.E., Rushworth M.F.S. (2007). Learning the value of information in an uncertain world. *Nature Neuroscience* 10(9), 1214–1221. doi:10.1038/nn1954 — Humans track volatility; ACC activity tracks it.
- †Yu A.J., Dayan P. (2005). Uncertainty, neuromodulation, and attention. *Neuron* 46(4), 681–692. doi:10.1016/j.neuron.2005.04.026 — A model: acetylcholine for expected, noradrenaline for unexpected uncertainty (context switches).
- †Browning M., Behrens T.E.J., Jocham G., O'Reilly J.X., Bishop S.J. (2015). Anxious individuals have difficulty learning the causal statistics of aversive environments. *Nature Neuroscience* 18(4), 590–596. doi:10.1038/nn.3961 — **Why P4b (over-generalised doubt) is a human-like signature.**
- †Eldar E., Rutledge R.B., Dolan R.J., Niv Y. (2016). Mood as representation of momentum. *Trends in Cognitive Sciences* 20(1), 15–24. doi:10.1016/j.tics.2015.07.010 — A theoretical proposal.
- †Simon H.A. (1967). Motivational and emotional controls of cognition. *Psychological Review* 74(1), 29–39. doi:10.1037/h0024127 — Emotion as the interruption mechanism.
- †Cabanac M. (1971). Physiological role of pleasure. *Science* 173(4002), 1103–1107. doi:10.1126/science.173.4002.1103 — Alliesthesia: how pleasant a stimulus feels depends on internal state.
- †Schaul T., Quan J., Antonoglou I., Silver D. (2016). Prioritized experience replay. *ICLR*; arXiv:1511.05952. — For the deferred emotion-prioritised replay.

### MU (ADR-E48): analogy, the jump, value from the body (to be verified — literature check running 2026-10-01)
- Hofstadter D.R. (1979). *Gödel, Escher, Bach.* — the MU-puzzle; stepping outside the system. **The name.**
- Hofstadter D.R., Mitchell M. (1995). The Copycat project: a model of mental fluidity and analogy-making. In *Fluid Concepts and Creative Analogies*, Basic Books. — Analogy with conceptual slippage. **MU's slippage.**
- Hofstadter D.R., Sander E. (2013). *Surfaces and Essences: Analogy as the Fuel and Fire of Thinking.* Basic Books. — Essences, not surfaces. **Felt similarity.**
- Gentner D. (1983). Structure-mapping: a theoretical framework for analogy. *Cognitive Science* 7(2), 155–170. — **MU's structure mapping.**
- Stephens D.W. (1981). The logic of risk-sensitive foraging preferences. *Animal Behaviour* 29, 628–629; Caraco T., Martindale S., Whittam T.S. (1980). An empirical demonstration of risk-sensitive foraging preferences. *Animal Behaviour* 28, 820–830. — The energy-budget rule. **Prediction M6.**
- Fujimoto S., van Hoof H., Meger D. (2018). Addressing function approximation error in actor-critic methods (TD3). *ICML*. — The simulation-first model of evidence.

### Contrast: dual-system (fast/slow) architectures — what ADR-E46 is NOT
- †NVIDIA: Bjorck J., Castañeda F., Cherniadev N., et al. (2025). GR00T N1: an open foundation model for generalist humanoid robots. arXiv:2503.14734. — A vision-language module (System 2) feeding a diffusion-transformer action module (System 1).
- †Figure AI (2025, 20 Feb). Helix: a vision-language-action model for generalist humanoid control. https://www.figure.ai/news/helix (a blog post). — System 2 at 7–9 Hz, System 1 at 200 Hz.
- Kahneman D. (2011). *Thinking, Fast and Slow.* Farrar, Straus and Giroux; Evans J.St.B.T., Stanovich K.E. (2013). *Perspectives on Psychological Science* 8(3), 223–241; Slovic P., Finucane M.L., Peters E., MacGregor D.G. (2007). The affect heuristic. *European Journal of Operational Research* 177(3), 1333–1352; Daw N.D., Niv Y., Dayan P. (2005). *Nature Neuroscience* 8, 1704–1711; Keramati M., Dezfouli A., Piray P. (2011). *PLoS Computational Biology* 7(5), e1002055. — The System 1/System 2 framing considered and withdrawn on 2026-10-01 (ADR-E45 note).

### Computational accounts of affect
- †Joffily M., Coricelli G. (2013). Emotional valence and the free-energy principle. *PLoS Computational Biology* 9(6), e1003094. — Valence as the negative rate of change of free energy. **E3 correlate.**
- †Hesp C., Smith R., Parr T., Allen M., Friston K.J., Ramstead M.J.D. (2021). Deeply felt affect: the emergence of valence in deep active inference. *Neural Computation* 33(2), 398–446. — Valence as confidence in one's own action model. **E3 correlate (policy confidence).**
- †Keramati M., Gutkin B. (2014). Homeostatic reinforcement learning for integrating reward collection and physiological stability. *eLife* 3, e04811. — Reward as drive reduction. **Our drive (math/02) and the caregiver's relief reward.**
- †Moerland T.M., Broekens J., Jonker C.M. (2018). Emotion in reinforcement learning agents and robots: a survey. *Machine Learning* 107(2), 443–480.
- †Man K., Damasio A. (2019). Homeostasis and soft robotics in the design of feeling machines. *Nature Machine Intelligence* 1, 446–452.

### Evolutionary biology of signalling between parent and offspring
- Trivers R.L. (1974). Parent–offspring conflict. *American Zoologist* 14(1), 249–264. — Why a child's and a parent's interests differ. **Why the call must be costly.**
- Godfray H.C.J. (1991). Signalling of need by offspring to their parents. *Nature* 352, 328–330; (1995). Signaling of need between parents and young: parent–offspring conflict and sibling rivalry. *American Naturalist* 146(1), 1–24. — Honest begging as a signalling equilibrium. **math/10 §3.**
- Zahavi A. (1975). Mate selection — a selection for a handicap. *Journal of Theoretical Biology* 53(1), 205–214; Spence M. (1973). Job market signaling. *Quarterly Journal of Economics* 87(3), 355–374. — Costly signalling / single crossing. **math/10 §3.**
- Lewis D. (1969). *Convention: A Philosophical Study.* Harvard University Press. — Signalling games.

### Homeostatic and embodied agents
- †Yoshida N., Daikoku T., Nagai Y., Kuniyoshi Y. (2024). Emergence of integrated behaviors through direct optimization for homeostasis. *Neural Networks*.
- †Horibe K., Yoshida N. (2024). Emergence of implicit world models from mortal agents. NeurIPS 2024 IMOL workshop; arXiv:2411.12304.
- †Yoshida N., Man K. (2025). Homeostatic coupling for prosocial behavior. arXiv:2506.12894.
- †Tsubamoto Y., Horii T. (2026). Dynamic representational synchrony through collective predictive coding: a computational model of parent–infant homeostatic co-regulation. arXiv:2605.07524.

### Developmental robotics
- †Asada M., Hosoda K., Kuniyoshi Y., Ishiguro H., Inui T., Yoshikawa Y., Ogino M., Yoshida C. (2009). Cognitive developmental robotics: a survey. *IEEE Transactions on Autonomous Mental Development* 1(1), 12–34.
- †Hiolle A., Lewis M., Cañamero L. (2014). Arousal regulation and affective adaptation to human responsiveness by a robot that explores and learns a novel environment. *Frontiers in Neurorobotics* 8, 17.
- Oudeyer P.-Y., Kaplan F., Hafner V.V. (2007). Intrinsic motivation systems for autonomous mental development. *IEEE Transactions on Evolutionary Computation* 11(2), 265–286.

### Multi-agent RL, communication, teaching
- †Foerster J., Assael Y.M., de Freitas N., Whiteson S. (2016). Learning to communicate with deep multi-agent reinforcement learning. *NeurIPS*.
- †Lazaridou A., Peysakhovich A., Baroni M. (2017). Multi-agent cooperation and the emergence of (natural) language. *ICLR*.
- †Ndousse K., Eck D., Levine S., Jaques N. (2021). Emergent social learning via multi-agent reinforcement learning. *ICML*, PMLR 139, 7991–8004.
- Matiisen T., Oliver A., Cohen T., Schulman J. (2020). Teacher–student curriculum learning. *IEEE Transactions on Neural Networks and Learning Systems* 31(9), 3732–3740 (arXiv:1707.00183, 2017). **math/07 progress credit.**
- Dennis M., Jaques N., Vinitsky E., Bayen A., Russell S., Critch A., Levine S. (2020). Emergent complexity and zero-shot transfer via unsupervised environment design (PAIRED). *NeurIPS*.

### Methods
- Schulman J., Wolski F., Dhariwal P., Radford A., Klimov O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Kapturowski S., Ostrovski G., Quan J., Munos R., Dabney W. (2019). Recurrent experience replay in distributed reinforcement learning (R2D2). *ICLR*. — Stored state + burn-in for recurrent replay.
- Williams R.J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning* 8, 229–256. — REINFORCE (parent, caregiver).
- Kingma D.P., Ba J. (2015). Adam: a method for stochastic optimization. *ICLR*; arXiv:1412.6980. — The bias correction of an exponential average started at zero; used for the belief tables (`first_full`, math/13 §2b).

### The framing
- Hofstadter D.R. (1979). *Gödel, Escher, Bach: an Eternal Golden Braid.* Basic Books. — Isomorphism as understanding; jumping out of the system (the MU-puzzle probes, B6).
