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
| Hafner et al. 2023 (DreamerV3); Hansen et al. 2024 (TD-MPC2): world models for control | learned world models; imagination for planning or policy learning; strong on robot benchmarks | a body the agent can lose; emotions that grow from it and set how it imagines, learns and grips; one-shot memory of what each touch did to the body, with emotion setting its doubt; a caregiver and generations (ADR-E53) |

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

### MU (ADR-E48): analogy, the jump, value from the body († = checked 2026-10-01 against Crossref / arXiv / PMLR / publisher)
- Hofstadter D.R. (1979). *Gödel, Escher, Bach.* Basic Books. — the MU-puzzle; stepping outside the system. **The name.**
- †Hofstadter D.R. (2001). Epilogue: Analogy as the core of cognition. In D. Gentner, K.J. Holyoak, B.N. Kokinov (Eds.), *The Analogical Mind*, pp. 499–538. MIT Press. doi:10.7551/mitpress/1251.003.0020
- †Hofstadter D.R., Mitchell M. (1995). The Copycat project: a model of mental fluidity and analogy-making. In Hofstadter & FARG, *Fluid Concepts and Creative Analogies*, ch. 5, pp. 205–267. Basic Books. — Analogy with conceptual slippage. **MU's slippage.** †Mitchell M. (1993). *Analogy-Making as Perception.* MIT Press.
- †Marshall J.B. (2006). A self-watching model of analogy-making and perception (Metacat). *J. Exp. Theor. Artif. Intell.* 18(3). doi:10.1080/09528130600758626 — a computational "jump out of the system". **Precedent for the MU jump.**
- †Hofstadter D.R., Sander E. (2013). *Surfaces and Essences.* Basic Books. — Essences, not surfaces. **Felt similarity.** †Hofstadter D.R. (2007). *I Am a Strange Loop.* Basic Books.
- †Gentner D. (1983). Structure-mapping: a theoretical framework for analogy. *Cognitive Science* 7(2), 155–170. doi:10.1207/s15516709cog0702_3; †Falkenhainer B., Forbus K.D., Gentner D. (1989). The structure-mapping engine: algorithm and examples. *Artificial Intelligence* 41(1), 1–63. doi:10.1016/0004-3702(89)90077-5 — **MU's structure mapping.**
- †Mitchell M. (2021). Abstraction and analogy-making in artificial intelligence. *Ann. N.Y. Acad. Sci.* 1505(1), 79–101. doi:10.1111/nyas.14619
- †Kansky K., et al. (2017). Schema Networks: zero-shot transfer with a generative causal model of intuitive physics. *ICML*, PMLR 70, 1809–1818; arXiv:1706.04317.
- †Harnad S. (1990). The symbol grounding problem. *Physica D* 42, 335–346. doi:10.1016/0167-2789(90)90087-6
- †Agarwal R., Schwarzer M., Castro P.S., Courville A., Bellemare M.G. (2021). Deep RL at the edge of the statistical precipice. *NeurIPS* 34; arXiv:2108.13264. — IQM and bootstrap intervals.
- †Hafner D. (2022). Benchmarking the spectrum of agent capabilities (Crafter). *ICLR 2022*; arXiv:2109.06780.
- †Knox W.B., Stone P. (2009). Interactively shaping agents via human reinforcement: the TAMER framework. *K-CAP '09*, 9–16. doi:10.1145/1597735.1597738
- Stephens D.W. (1981). The logic of risk-sensitive foraging preferences. *Animal Behaviour* 29, 628–629; Caraco T., Martindale S., Whittam T.S. (1980). An empirical demonstration of risk-sensitive foraging preferences. *Animal Behaviour* 28, 820–830. — The energy-budget rule. **Prediction M6.**
- Fujimoto S., van Hoof H., Meger D. (2018). Addressing function approximation error in actor-critic methods (TD3). *ICML*. — The simulation-first model of evidence.

- Anderson J.R. (1991). The adaptive nature of human categorization. *Psychological Review* 98(3), 409–429. — Rational categorisation with a Chinese-restaurant-like prior. **MU concepts (math/16 §7.2).** (To verify.)

### MU positioning — the closest work (checked 2026-10-01; recheck before submission)
**Claim:** analogy whose similarity is *felt effect on the body*, and one affect state that jointly sets memory trust,
exploration, and when to jump or call the parent — in manipulation. **Do not claim "first"** for analogical manipulation,
hidden-property inference, help-seeking robots or affect-modulated learning.
- *Analogical skill transfer* (similarity = shape, vision, semantics, or a human's match): MAGIC (Liu et al., ICRA 2025, arXiv:2411.09627; "contact analogies" by shape); Adapting by Analogy (Gupta, Admoni & Bajcsy, CoRL 2025, arXiv:2506.12678; a human picks the matching known situation); Robo-ABC (Ju et al., ECCV 2024, arXiv:2401.07487); DINOBot (Di Palo & Johns, ICRA 2024, arXiv:2402.13181); Instant Policy (Vosylius & Johns, ICLR 2025, arXiv:2411.12633; 1–2 demos, no gradient updates); Fitzgerald et al. 2018 (doi:10.1145/3277905). **MU's test against them: objects that look alike but act differently (M7).**
- *Hidden physical properties from a few contacts:* Kruzliak et al., IROS 2024 (arXiv:2404.07344; a Bayesian network over mass, material and stiffness, actions by information gain); Yang, Si, Xu, Temel & Kroemer 2026 (arXiv:2609.33235, posted 27 Sep 2026); RMA² (Liang, Ellis & Henriques, CVPR 2024, arXiv:2312.04670; implicit, gradient-free adaptation); ASID (arXiv:2404.12308); Sinapov et al. 2014 (doi:10.1016/j.robot.2012.10.007; object categories from what actions do); Cully et al. 2015 (doi:10.1038/nature14422; adaptation in a few trials).
- *Affect modulating learning:* Doya 2002 (doi:10.1016/S0893-6080(02)00044-8); Moerland et al. 2018 (arXiv:1705.05172); EILS (Tiwari 2025, arXiv:2512.22200; curiosity sets entropy, stress plasticity, confidence the trust region — a short preprint with no results); Kirtay, Hafner, Asada & Oztop 2023 (*IEEE TCDS* 15(4), doi:10.1109/TCDS.2023.3235974; emotion from the robot's energy budget sets trust in a helper); Assunção et al. 2023 (arXiv:2302.06615); Man & Damasio 2019 (doi:10.1038/s42256-019-0103-7); Kuehn & Haddadin 2017 (robot pain, doi:10.1109/LRA.2016.2536360).
- *Asking for help:* KnowNo (Ren et al., CoRL 2023, arXiv:2307.01928; never needs less help); COIL (Vats et al., RSS 2025, arXiv:2505.00490); ThriftyDAgger (arXiv:2109.08273); Hiolle et al. 2014 (doi:10.3389/fnbot.2014.00017).
- *Small, data-efficient learners:* HIL-SERL (Luo et al., *Science Robotics* 2025, arXiv:2410.21845); episodic RL with structural similarity (Foster & Jones, arXiv:1712.10070). "Human-like efficiency" is claimed only in Atari (BBF arXiv:2305.19452; EfficientZero arXiv:2111.00210) and physics puzzles (Allen et al., PNAS 2020) — **MU must not claim it for manipulation without a human baseline.**

### MU-2 emotion and the parent (checked 2026-10-07)
- Yu A.J., Dayan P. (2005). Uncertainty, neuromodulation, and attention. *Neuron* 46(4), 681–692. doi:10.1016/j.neuron.2005.04.026. — Expected uncertainty (known variability; ACh) vs unexpected uncertainty (change; NE). OBS 5.62: E1 treats a look-alike mixture (expected) as change (unexpected).
- Gopnik A. (2020). Childhood as a solution to explore–exploit tensions. *Phil. Trans. R. Soc. B* 375, 20190502. doi:10.1098/rstb.2019.0502. — A long, protected childhood allows broad exploration before exploitation; the parent in OBS 5.63 protects exactly the bold early phase.
- Vygotsky L.S. (1978). *Mind in Society: The Development of Higher Psychological Processes* (M. Cole, V. John-Steiner, S. Scribner, E. Souberman, eds.). Harvard University Press. — The zone of proximal development: what a child does with a skilled helper it later does alone; the target of internalisation by imitation (OBS 5.63).
- Harris P.L., Corriveau K.H. (2011). Young children's selective trust in informants. *Phil. Trans. R. Soc. B* 366(1567), 1179–1187. doi:10.1098/rstb.2010.0321. — Children trust informants by their track record; `MU2EG` learns how far to trust its parent from whether its advice held.

### MU-2 v1: fear of the irreversible, and gentle feeling first (checked 2026-10-02)
- †Delage E., Mannor S. (2010). Percentile optimization for Markov decision processes with parameter uncertainty. *Operations Research* 58(1), 203–213. — Acting on a percentile of the uncertain value instead of its mean; MU-2 v1 acts on an upper credible bound of P(break) ("fear the irreversible").
- †Moldovan T.M., Abbeel P. (2012). Safe exploration in Markov decision processes. *ICML*. — Safety as ergodicity: exploration must avoid states it cannot come back from. MU-2 v1 explores what can be undone (a slip) and fears what cannot (a break).
- †Johansson R.S., Westling G. (1984). Roles of glabrous skin receptors and sensorimotor memory in automatic control of precision grip when lifting rougher or more slippery objects. *Experimental Brain Research* 56, 550–564. — People set grip force from sensorimotor memory of the object and correct it from touch; the human pattern behind MU-2's "recall, feel gently, then grip".

### Contrast: dual-system (fast/slow) architectures — what ADR-E46 is NOT
- †NVIDIA: Bjorck J., Castañeda F., Cherniadev N., et al. (2025). GR00T N1: an open foundation model for generalist humanoid robots. arXiv:2503.14734. — A vision-language module (System 2) feeding a diffusion-transformer action module (System 1).
- †Figure AI (2025, 20 Feb). Helix: a vision-language-action model for generalist humanoid control. https://www.figure.ai/news/helix (a blog post). — System 2 at 7–9 Hz, System 1 at 200 Hz.
- Kahneman D. (2011). *Thinking, Fast and Slow.* Farrar, Straus and Giroux; Evans J.St.B.T., Stanovich K.E. (2013). *Perspectives on Psychological Science* 8(3), 223–241; Slovic P., Finucane M.L., Peters E., MacGregor D.G. (2007). The affect heuristic. *European Journal of Operational Research* 177(3), 1333–1352; Daw N.D., Niv Y., Dayan P. (2005). *Nature Neuroscience* 8, 1704–1711; Keramati M., Dezfouli A., Piray P. (2011). *PLoS Computational Biology* 7(5), e1002055. — The System 1/System 2 framing considered and withdrawn on 2026-10-01 (ADR-E45 note).

### Computational accounts of affect
- †Joffily M., Coricelli G. (2013). Emotional valence and the free-energy principle. *PLoS Computational Biology* 9(6), e1003094. — Valence as the negative rate of change of free energy. **E3 correlate.**
- †Hesp C., Smith R., Parr T., Allen M., Friston K.J., Ramstead M.J.D. (2021). Deeply felt affect: the emergence of valence in deep active inference. *Neural Computation* 33(2), 398–446. — Valence as confidence in one's own action model. **E3 correlate (policy confidence).**
- Shenhav A., Botvinick M.M., Cohen J.D. (2013). The expected value of control: an integrative theory of anterior cingulate cortex function. *Neuron* 79(2), 217–240. — How much cognitive control to spend is chosen by its expected payoff minus its cost. ADR-E53: MU's choice of how much to imagine, learned from what its imagination did to its body.
- Lieder F., Griffiths T.L. (2017). Strategy selection as rational metareasoning. *Psychological Review* 124(6), 762–794. — Learning which way of thinking pays in which situation. ADR-E53, mental acts.
- Kool W., Botvinick M. (2018). Mental labour. *Nature Human Behaviour* 2, 899–908. — Thinking is costly and the cost shapes choices. ADR-E53: imagination costs MU energy (IDEA §0, pressure 4).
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

## CausalWorld and TriFinger: published reference points (collected 2026-10-09; OBS 5.89)

- **Ahmed et al., CausalWorld, ICLR 2021 (arXiv 2010.04296).**
  - PPO 100M / SAC 10M / TD3 10M steps; joint-position control at 83.3 Hz; dense shaped reward; 5 seeds.
  - Evaluation: protocols P0–P11, 200 episodes, mean last fractional success. The paper prints no numbers.
  - Bars read from the vector data of Figs. 5/10: `Step 1/results/external/causalworld_fig10_bar_values.csv`; Fig. 4
    training curves: `causalworld_fig4_training_curves.json`.
  - Released PPO actors: `causal_world/assets/baseline_actors` (pushing_ppo_curr1, picking_ppo_curr1,
    pick_and_place_ppo_curr0, stacking2_ppo_curr1).
  - The four benchmark tasks, from the CSV (mean over P0–P11 of the best of the 9 agents per protocol / the best single
    agent): pushing 0.804 / SAC(2) 0.723; picking 0.626 / PPO(1) 0.614; pick_and_place 0.400 / SAC(0) 0.376;
    stacking2 0.330 / PPO(1) 0.329 (11 protocols).
  - Scoring, read from the source (2026-10-15, `base_task.py` `_goal_reward`): fractional success is the sum, over every
    goal box and every movable block, of their bounding-box overlap, divided by the total goal volume. Blocks are not
    matched to goals. Success is > 0.9.
  - stacking2: two goal boxes, the top one a block's height above the bottom one. One block pushed onto the bottom goal
    scores 0.5. The best published P0 is exactly 0.50, so no published agent stacks.
    - Observation: block 1 at 28–44, block 2 at 45–61, goal 1 at 62–72, goal 2 at 73–83.
    - MU's fixed slots (`GPOS` 49:52) would read block 2, not the goal.
  - pick_and_place: a static wall (0.5 × 0.015 m) splits the arena at y = 0.
    - The block starts at y −0.09; the goal is at +0.09.
    - Only the wall's height is intervened: 6.5 cm by default, 2–6.5 cm in space A, 6.5–10 cm in space B.
    - The wall is fixed, so it never scores.
    - Observation: pushing's layout, plus the wall at 56–66.
    - On P0, SAC(0) scores 0.985, PPO(0) 0.794 and TD3(0) 0.724, so the published agents really lift the block over the wall.
- **Kang et al., multi-objective curricula (MOC), CoRL 2022 (arXiv 2110.03032).**
  - PPO, 10M steps, their own goal families (not P0–P11); 3 seeds.
  - Fractional success, read from vector Fig. 2/11 data (MOC / GoalGAN / ALP-GMM):
    - pushing 0.76 / 0.28 / 0.17;
    - picking 0.99 / 0.47 / 0.62;
    - pick-and-place 0.70 / 0.19 / 0.19;
    - stacking 0.70 / 0.28 / 0.37.
- **Wang & Jin, ASME IDETC 2024 (arXiv 2403.17266; JCISE 25(8) 081003, 2025).**
  - SAC transfer between custom pushing tasks: size, goal and mass (mass up to 0.5 kg, unobserved); their own ID/OOD
    tests.
  - Fractional success from scratch 0.78–0.97, fine-tuned 0.80–0.97 (plot readings).
- **Wang & Jin, KCAC (arXiv 2505.10522).** SAC on a modified stacking2 with a grasp/pick curriculum. About 1,500
  episodes to ≈0.97 top-block success, vs ≈2,500 for direct learning with a redesigned reward; the original reward stays
  at 0.
- **TriFinger sample efficiency:**
  - Real-robot DDPG reaching: 700 episodes, 23 min (arXiv 2008.03596).
  - RRC 2021 winner (DDPG+HER, simulation): about 10M steps ≈ 6 simulated days (arXiv 2109.15233, 2205.09683).
  - Allshire et al. (IROS 2022): PPO in IsaacGym, 1B steps in 6 h (4B with domain randomization); 82.5% real 6-DoF
    reposing.
  - Gürtler et al. (ICLR 2023): PPO experts push 0.99 at 0.83B steps, lift 0.87 at 1.72B; offline CRR on real data
    push 0.87, lift 0.57.
- **Model-based / world-model / planning work on CausalWorld (search to Oct 2026).** No paper reports the official
  P0–P11 protocols for pushing, picking, pick_and_place or stacking2.
  - **CausalDyna** (ICLR 2022 submission; MBPO-style). Custom mass and friction splits; picking unseen-mass
    fractional success 0.37 → 0.47.
  - **Object-centric model-based work** (STICA arXiv 2511.14262, ROCA 2310.17178, ObjectZero 2601.06604, COMET
    2606.14418). A custom one-finger "Object Reaching" task (Yoon et al. 2302.04419), with DreamerV3 / TD-MPC2 baselines.
  - **COMPAS and Do-JEPA.** Prediction only.
  - **CausalCF** (arXiv 2211.05551; model-free SAC). Uses all 12 protocols, plot only.
  - **OILCA** (arXiv 2310.04706). Returns, space A → B.
  - So MU appears to be the first model-based / planning agent scored on CausalWorld's own protocols.
- **CausalCF** (arXiv 2211.05551; AAMAS 2023 ARMS workshop). SAC, 7M steps, skip_frame 3, 834-step episodes. The
  official P0–P11, 200 episodes, but scored with the **full integrated** fractional success (mean over all steps), not
  the last-step one.
  - Fig. 4b, digitized, P0…P11; best method CausalCF(iter), pushing:
    .98 .98 .98 .67 .54 .98 .22 .76 .28 .20 .67 .35.
  - Picking ("Intervene"): .97 .97 .41 .91 .22 .90 .01 .24 .01 ~0 .31 .02.
  - Compare with MU's "full" metric.
- **CausalDyna** (ICLR 2022 submission, openreview uy602F8cTrh). MBPO-style; its state **includes mass and friction
  explicitly** (in MU they are hidden); its own splits.
  - Unseen-range average fractional success (CausalDyna / MBPO / SAC): picking mass 0.47 / 0.37 / 0.30; pushing mass
    0.87 / 0.70 / 0.25; pushing friction 0.82 / 0.83 / 0.48.
  - Budgets: 600k steps (pushing), 1.2M (picking).
- **Pinneri et al., iCEM: Sample-efficient Cross-Entropy Method for Real-time Planning, CoRL 2020 (arXiv
  2008.06389).** CEM-MPC with temporally correlated ("colored", power spectrum 1/f^β) action noise, elites kept across
  iterations and shifted in time.
  - Reports large gains in manipulation and locomotion with far fewer samples.
  - MU adopts the colored noise (OBS 5.112): a held grip and a steady rise need the same plan variable at every step
    of the horizon, which white noise almost never samples.
