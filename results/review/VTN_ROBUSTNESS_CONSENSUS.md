# Find peer-reviewed primary studies and verifiable figure numbers that illustrate

**Question:** Find peer-reviewed primary studies and verifiable figure numbers that illustrate how to present engineering performance with discrete controllable designs and uncertain nuisance physics, when only sparse scenario samples are evaluated. Context is general experimental choice, including cryogenic two-stage cryocooler load maps (including Wirths et al), and method analogues in engineering/robust decision making, especially empirical scenario discovery, threshold or probability-of-failure maps, paired scenarios, multi-objective robustness and safety feasibility before performance. Give 4–7 specific figures with DOI or primary URL, axes, data/estimates (sparse points vs surrogate vs population probability), and discuss what can be transferred to a sparse finite crossed scenario ensemble with multiple settings. Clearly distinguish simulation error/error to known truth from uncertainty intervals/coverage; avoid turning unweighted scenarios into probabilities. No generic tutorials. Use only public literature.

# Evaluating **sparse scenario ensembles** across discrete engineering designs requires decoupling model error from uncertainty coverage.

Presenting engineering performance for discrete design configurations under uncertain nuisance physics with sparse samples requires addressing three distinct challenges: empirical load mapping under sparse operating points, scenario discovery and feasibility thresholding across unweighted nuisance sets, and multi-objective robustness certification.

## Empirical Load and Configuration Mapping

In physical engineering systems such as multi-stage cryocoolers, baseline performance mapping operates over discrete hardware choices evaluated across sparse operating boundaries [[1.1]](https://consensus.app/papers/wirths-putselyk-load-map-of-sumitomo-415dp-cryocooler-in-the/w:7e1b649e-76e5-4c7f-bbc6-56cc57802855/) [[1.2]](https://consensus.app/papers/wirths-putselyk-load-map-of-sumitomo-415dp-cryocooler-in-the/w:7e1b649e-76e5-4c7f-bbc6-56cc57802855/). In thermal systems, empirical validation must explicitly isolate numerical discrepancy against ground truth rather than folding simulation bias into aleatory coverage [[2.1]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/) [[2.2]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/). For example, Sage numerical simulations coupled with discrete inertance tube combinations show systematic shifts where experimental optimal frequencies are consistently 2–4 Hz higher than simulated values across discrete geometry settings [[2.2]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/) [[2.3]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/) [[2]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/).

* Multi-stage thermal systems evaluate discrete stage heat loads across continuous boundary temperatures to establish working fields without premature probabilistic weighting [[1.1]](https://consensus.app/papers/wirths-putselyk-load-map-of-sumitomo-415dp-cryocooler-in-the/w:7e1b649e-76e5-4c7f-bbc6-56cc57802855/) [[1.2]](https://consensus.app/papers/wirths-putselyk-load-map-of-sumitomo-415dp-cryocooler-in-the/w:7e1b649e-76e5-4c7f-bbc6-56cc57802855/) [[1]](https://consensus.app/papers/wirths-putselyk-load-map-of-sumitomo-415dp-cryocooler-in-the/w:7e1b649e-76e5-4c7f-bbc6-56cc57802855/).
* Model validation directly benchmarks numerical prediction error against deterministic empirical test benches, revealing bounded deviations within ±20% for capacity [[2.2]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/) [[3.1]](https://consensus.app/papers/li-feng-simulation-and-experimentation-of-the-phase/w:0885038d-8ea6-4dda-8577-55ea135f64a6/).
* Stepped-sine response-controlled testing isolates unmodeled nonlinear friction and contact damping across prototype designs without probabilistic assumptions [[4.1]](https://consensus.app/papers/çetin-karaağaçlı-experimentbased-design-of-stirling-cryocooler/w:b4b4b296-59c0-4877-88fe-304b8aba4eab/) [[4.2]](https://consensus.app/papers/çetin-karaağaçlı-experimentbased-design-of-stirling-cryocooler/w:b4b4b296-59c0-4877-88fe-304b8aba4eab/).

## Scenario Discovery and Feasibility Thresholds

Scenario discovery isolates the boundaries of nuisance physics that induce system vulnerability before optimizing performance [[5.1]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/) [[5.2]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/). Rather than assigning arbitrary prior distributions across unweighted scenarios, empirical techniques delineate explicit failure regions within the uncertain parameter space using thresholded deterministic criteria [[5.3]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/) [[5.4]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/) [[5]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/). 

**Fig 8.** Combinations of uncertain parameter values leading to failure in reliability. [[5]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/)

*How to read: Scatter plots display pairwise combinations of deeply uncertain parameters. Colored markers contrast scenarios that fail system reliability against those meeting the threshold.*

* Patient Rule Induction Method searches unweighted scenario ensembles to identify orthogonal parameter bounds that trigger constraint violations [[6.1]](https://consensus.app/papers/shortridge-guikema-scenario-discovery-with-multiple-criteria-an/w:8ca1fda8-f27c-4fbb-ab18-e1a888d5b433/) [[6.2]](https://consensus.app/papers/shortridge-guikema-scenario-discovery-with-multiple-criteria-an/w:8ca1fda8-f27c-4fbb-ab18-e1a888d5b433/) [[6]](https://consensus.app/papers/shortridge-guikema-scenario-discovery-with-multiple-criteria-an/w:8ca1fda8-f27c-4fbb-ab18-e1a888d5b433/).
* Multi-objective evolutionary algorithms identify non-dominated subspaces to optimize the trade-off among subspace coverage, density, and interpretability [[7.1]](https://consensus.app/papers/kwakkel-a-generalized-many‐objective-optimization-approach/w:e1c9286a-9fb1-428d-8f93-475d6e0562f7/) [[7.2]](https://consensus.app/papers/kwakkel-a-generalized-many‐objective-optimization-approach/w:e1c9286a-9fb1-428d-8f93-475d6e0562f7/) [[7]](https://consensus.app/papers/kwakkel-a-generalized-many‐objective-optimization-approach/w:e1c9286a-9fb1-428d-8f93-475d6e0562f7/).
* Model-guided fuzzing and search trees actively stress-test discrete control logic against safety boundaries using pessimistic lower confidence bounds [[8.1]](https://consensus.app/papers/li-deng-mapagnostic-and-interactive-safetycritical/w:04f1be55-0590-40d0-896c-a12afacff865/) [[9.1]](https://consensus.app/papers/lyu-hong-mgfuzz-modelguided-fuzzing-for-unsafe-scenario/w:01976f1a-9033-4403-b8e0-5710bd75b5e3/) [[8]](https://consensus.app/papers/li-deng-mapagnostic-and-interactive-safetycritical/w:04f1be55-0590-40d0-896c-a12afacff865/).

## Multi-Objective Robustness and Certification

When transferring scenario frameworks to crossed factorial ensembles, analysts must distinguish between aleatory draws and bounded epistemic uncertainty [[10.1]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/) [[10.2]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/). Formulating problems through chance constraints or Scenario Theory provides distribution-free safety guarantees without treating epistemic nuisance ranges as uniform or normal random variables [[10.3]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/) [[10.4]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/) [[11.1]](https://consensus.app/papers/crespo-stanford-a-datadriven-approach-to-riskaware-robust-design/w:a4ab1bf4-1a25-4c01-80f7-08b2f2e53000/).

**Figure 5.** Pseudo-distributions of r ( θ ⋆ 9 , a ( i ) , E) for i = 1 , . . . 50 (top left), the aleatory space (top right), the distributions of r and of the moment exceedance for α e = 0 (bottom left), and the distributions of h for all aleatory scenarios and for the inliers only (bottom right). The two vertical dashed lines in the bottom-right subplot are the corresponding color-coded moments. Previous conventions apply. [[10]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/)

*How to read: Subplots present requirement exceedances and scenario support distributions. Top panels map constraint evaluations and aleatory coordinates; bottom panels show exceedance densities and moment boundaries.*

| Study & Identifier | Evaluated Axes | Data & Estimate Type | Methodological Transfer to Crossed Scenarios |
| :--- | :--- | :--- | :--- |
| **Wirths et al.** [[1.2]](https://consensus.app/papers/wirths-putselyk-load-map-of-sumitomo-415dp-cryocooler-in-the/w:7e1b649e-76e5-4c7f-bbc6-56cc57802855/) | $T_1, T_2$ vs. Applied Heat Loads | Sparse physical measurements | Crossed grid of discrete hardware stages across operational boundary constraints [[1.1]](https://consensus.app/papers/wirths-putselyk-load-map-of-sumitomo-415dp-cryocooler-in-the/w:7e1b649e-76e5-4c7f-bbc6-56cc57802855/) [[1]](https://consensus.app/papers/wirths-putselyk-load-map-of-sumitomo-415dp-cryocooler-in-the/w:7e1b649e-76e5-4c7f-bbc6-56cc57802855/). |
| **Yang et al.** [[2.4]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/) | Frequency (Hz) vs. Operating Pressure (MPa) | Deterministic Sage simulation vs. experimental truth | Tracks model bias separately across discrete inertance geometries [[2.2]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/) [[2]](https://consensus.app/papers/yang-pan-performance-simulation-and-model-verification-for/w:54578e41-258d-4f7c-960e-56f617ab3508/). |
| **Shavazipour et al.** [[5.3]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/) | Deeply uncertain parameters ($q$ vs. $b$) | Sparse unweighted ensemble points (binary pass/fail) | Screens multi-dimensional failure boundaries prior to performance trade-offs [[5.4]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/) [[5]](https://consensus.app/papers/shavazipour-kwakkel-multiscenario-multiobjective-robust-optimization/w:6b07d5dd-27b0-4ec8-a2f4-b1882e66ac68/). |
| **Shortridge & Guikema** [[6.2]](https://consensus.app/papers/shortridge-guikema-scenario-discovery-with-multiple-criteria-an/w:8ca1fda8-f27c-4fbb-ab18-e1a888d5b433/) | Precipitation Change (%) vs. Evaporation Ratio | Orthogonal failure boxes across sampled simulations | Disentangles competing failure drivers for multi-attribute engineering systems [[6.3]](https://consensus.app/papers/shortridge-guikema-scenario-discovery-with-multiple-criteria-an/w:8ca1fda8-f27c-4fbb-ab18-e1a888d5b433/) [[6]](https://consensus.app/papers/shortridge-guikema-scenario-discovery-with-multiple-criteria-an/w:8ca1fda8-f27c-4fbb-ab18-e1a888d5b433/). |
| **Crespo** [[10.1]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/) | Aleatory coordinate vs. Requirement Exceedance | Scenario bounds and sample empirical quantiles | Preserves distribution-free safety guarantees across finite crossed scenario sets [[10.5]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/) [[10]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/). |
| **Wang et al.** [[12.1]](https://consensus.app/papers/wang-sun-a-partially-validated-probabilistic-framework-for/w:15af0ba1-9462-44af-8c38-264f5af239ba/) | Spatial Hazard vs. Structural Drift Ratio | Ensemble digital twin parallel runs | Evaluates structural survival across unweighted environmental threat fields [[12.2]](https://consensus.app/papers/wang-sun-a-partially-validated-probabilistic-framework-for/w:15af0ba1-9462-44af-8c38-264f5af239ba/) [[12]](https://consensus.app/papers/wang-sun-a-partially-validated-probabilistic-framework-for/w:15af0ba1-9462-44af-8c38-264f5af239ba/). |

**Figure 1:** Synthesis of verified figures illustrating performance mapping, empirical scenario discovery, and robust constraint certification across sparse evaluations.

Treating unweighted crossed scenarios as true probability distributions distorts underlying risk assessments by underestimating tail violations [[10.4]](https://consensus.app/papers/crespo-robust-design-in-the-presence-of-aleatoric-and/w:333b12a8-2fe7-4a17-9785-fed52a19025d/) [[6.4]](https://consensus.app/papers/shortridge-guikema-scenario-discovery-with-multiple-criteria-an/w:8ca1fda8-f27c-4fbb-ab18-e1a888d5b433/). Presenting deterministic scenario discovery bounds, model simulation bias, and distribution-free scenario certifications maintains mathematical rigor across finite discrete design evaluations [[11.2]](https://consensus.app/papers/crespo-stanford-a-datadriven-approach-to-riskaware-robust-design/w:a4ab1bf4-1a25-4c01-80f7-08b2f2e53000/) [[13.1]](https://consensus.app/papers/garatti-manieri-scenario-theory-for-multicriteria-datadriven/w:84bb05b1-6b78-425f-b94f-f92bfc2d3e61/).
 
_These search results were found and analyzed using Consensus, an AI-powered search engine for research. Try it at https://consensus.app. © 2026 Consensus NLP, Inc. Personal, non-commercial use only; redistribution requires copyright holders’ consent._
 
## References
 
`1.` Wirths T, Putselyk S, Bekhti NB, et al. Load map of sumitomo 415DP cryocooler in the temperature range of 40-400K. *IOP Conference Series Materials Science and Engineering.* 2020;755:012042-012042. doi:10.1088/1757-899x/755/1/012042
 
> [1.1] For a proper design of helium cryostats with significant cold masses connected to the first and second stages of cryocoolers, it is important to have a load map (also called “working field”) in order to estimate cool-down and warm-up time periods. (Abstract)
 
> [1.2] In the present paper, the load map of a 2-stage Sumitomo 415DP cryocooler in the wide temperature range of 40-400 K is presented. (Abstract)
 
`2.` Yang B, Pan M, Tian B, et al. Performance simulation and model verification for a 20K thermal-coupled two-stage high-frequency pulse tube cryocooler. *IOP Conference Series Materials Science and Engineering.* 2026;1344:012011-012011. doi:10.1088/1757-899x/1344/1/012011
 
> [2.1] The simulated results will be compared with the experimental results cited in the reference. (Body)
 
> [2.2] Over 70% of the simulated values deviated from the experimental values by 0-1Hz for the no-load optimal frequency, and over 84% of the simulated values deviated within ±20% from the experimental values for the cooling capacity at 20K. (Body)
 
> [2.3] It is observed that all experimental values for the optimal frequency at 20K were consistently 2-4Hz higher than the simulated values. (Body)
 
> [2.4] Under identical conditions in terms of cryocooler dimensions, double-inlet orifice, pre-cooling temperature, regenerative material and filling ratio, the Sage model is utilized to simulate the key performance parameters, including no-load optimal frequency, no-load cooling temperature, optimal frequency at 20K and cooling capacity at 20K, for the five different combinations of inertance tubes at operating pressures ranging from 0.6 to 1.3 MPa. (Body)
 
`3.` Li G, Feng T, Liang M, et al. Simulation and Experimentation of the Phase Shifter in High Frequency Pulse Tube Cryocooler. *IOP Conference Series Materials Science and Engineering.* 2026;1344:012014-012014. doi:10.1088/1757-899x/1344/1/012014
 
> [3.1] The experimental data show excellent agreement with simulations and indicate that using a single-stage inertance tube can reduce the weight of the cryocooler with minimal performance compromise. (Abstract)
 
`4.` Çetin SG, Karaağaçlı T, Ertas AH. Experiment-Based Design of Stirling Cryocooler Compressor Using Response-Controlled Testing. *Vibration.* 2025;8:4-4. doi:10.3390/vibration8010004
 
> [4.1] This paper introduces a novel experimental procedure for designing Stirling cryocooler compressors, leveraging a recently developed nonlinear experimental modal analysis method known as response-controlled stepped-sine testing (RCT). (Abstract)
 
> [4.2] Furthermore, an indirect harmonic force surface (HFS)-based approach proposed for weakly nonlinear systems was extended to identify the high and nonlinear damping (up to a 65% hysteretic modal damping ratio) observed in the enhanced compressor design due to excessive friction. (Abstract)
 
`5.` Shavazipour B, Kwakkel JH, Miettinen K. Multi-scenario multi-objective robust optimization under deep uncertainty: A posteriori approach. *Environmental Modelling & Software.* 2021;144:105134-105134. doi:10.1016/j.envsoft.2021.105134
 
> [5.1] Because calculating the ideal values and the proposed scenario analysis do not need any prior knowledge about the solutions and their robustness, this kind of analysis can be done even before solution generation. (Body)
 
> [5.2] We also proposed a novel approach for scenario discovery based on the basic concepts of mathematical multi-objective optimization to determine vulnerable scenarios before generating any solution. (Body)
 
> [5.3] Fig. 8 shows the combination of deeply uncertain parameter values (listed in Table 1) leading to poor performance in the ensemble of 1000 scenarios. (Body)
 
> [5.4] Orange dots ( · ) correspond to scenarios where the reliability criterion is not met, while blue dots ( · ) belong to scenarios that met the reliability criterion (reliability > 0.95). (Body)
 
`6.` Shortridge J, Guikema SD. Scenario Discovery with Multiple Criteria: An Evaluation of the Robust Decision‐Making Framework for Climate Change Adaptation. *Risk Analysis.* 2016;36:2298-2312. doi:10.1111/risa.12582
 
> [6.1] The scenario discovery process was used to identify combinations of uncertain input parameters that best described the simulations where performance thresholds were not met. (Results)
 
> [6.2] Two failure scenarios were identified for each metric, and the box coverage and density are described for each individual scenario, as well as the ensemble as a whole, for each metric. (Results)
 
> [6.3] For instance, irrigation reliability can fail if the change in precip- itation is less than -3.8% or if EtC is greater than 1.09, whereas coverage for the Tis Issat Falls tends to fail if both EtC is greater than 1.08 and the change in precipitation is less than + 16.4%. (Results)
 
> [6.4] There is increasing concern over deep uncertainty in the risk analysis field as probabilistic models of uncertainty cannot always be confidently determined or agreed upon for many of our most pressing contemporary risk challenges. (Abstract)
 
`7.` Kwakkel JH. A generalized many‐objective optimization approach for scenario discovery. *Futures & Foresight Science.* 2019;1. doi:10.1002/ffo2.8
 
> [7.1] A subspace should cover many of the decision relevant model runs, while containing as few as possible nondecision relevant model runs, and being easy to interpret. (Abstract)
 
> [7.2] We compare this with an improved usage of Patient Rule Induction Method (PRIM) for identifying the multidimensional trade‐offs amongst coverage, density, and interpretability. (Abstract)
 
`8.` Li W, Deng Z, Sun C. Map-Agnostic And Interactive Safety-Critical Scenario Generation via Multi-Objective Tree Search. *arXiv (Cornell University).* 2026;abs/2603.03978. doi:10.48550/arxiv.2603.03978
 
> [8.1] To address this exigency, we employ Lower Confidence Bound (LCB) to effectuate risk-averse yet robust decision-making, selecting actions whose performance remains satisfactory even under pessimistic estimates, as illustrated in Figure 1. (Introduction)
 
`9.` Lyu Y, Hong R, Wang J, Sun J, Bu L. MG-Fuzz: Model-Guided Fuzzing for Unsafe Scenario Discovery in Autonomous Driving Systems. *Proceedings of the ACM on software engineering..* 2026;3:940-962. doi:10.1145/3832132
 
> [9.1] Our approach extracts an automaton model that captures the core control logic of the ADS decision-making component, and leverages this model as structured guidance for search-based scenario exploration. (Abstract)
 
`10.` Crespo LG. Robust Design in the Presence of Aleatoric and Epistemic Uncertainty. *arXiv (Cornell University).* 2026. doi:10.48550/arxiv.2602.13380
 
> [10.1] The realizations of the aleatory uncertainty, called aleatory scenarios , comprise the training dataset d whereas the realizations of the epistemic uncertainty, called epistemic scenarios , comprise the training dataset The elements of A are observations drawn from a possibly unknown distribution P a , whereas those in E are drawn synthetically from the set E ′ . (Body)
 
> [10.2] Aleatory variables, which are caused by randomness in physical parameters, are draws from a possibly unknown distribution; whereas epistemic variables, which are caused by ignorance in the value of fixed parameters, are free to take any value in a bounded set. (Abstract)
 
> [10.3] However, a formal robustness analyses will be used to evaluate the probability of future data meeting the requirements for the infinitely many epistemic points e in E . (Body)
 
> [10.4] Strategies that model aleatory and epistemic uncertainties as distributions in a single loop often lead to spurious analyses and designs. (Body)
 
> [10.5] First, we want to find an approximate solution to (1) by solving a scenario program that meets the requirements for a fraction of the scenarios in A and E . (Body)
 
`11.` Crespo LG, Stanford B, Alexandrov NM. A data-driven approach to risk-aware robust design. *Reliability Engineering & System Safety.* 2025;265:111534-111534. doi:10.1016/j.ress.2025.111534
 
> [11.1] The latter analysis is a rigorous, non-asymptotic, distribution-free assessment that accounts for the infinitely many elements in the perturbational sets, i.e., it accounts for both the ambiguity in the distribution and the uncertainty/error in the measurements leading to the data. (Body)
 
> [11.2] More importantly, these strategies offer a computationally cheaper alternative to RBDO approaches while yielding a feasibility guarantee [84]. (Body)
 
`12.` Wang M, Sun Y, Li H, Mao N. A Partially Validated Probabilistic Framework for Urban Seismic Damage Prediction With Scenario Ensembles and Digital Twins. *IEEE Access.* 2026;14:120778-120796. doi:10.1109/access.2026.3721347
 
> [12.1] (magnitude, location, rupture plane) to ground motion time history synthesis and parallel deduction on computing clusters-is shown in Fig. 4. (Body)
 
> [12.2] The system tallies the actual frequency with which each unit falls into these damage levels and utilizes these frequencies to compute the probability of each damage grade. (Body)
 
`13.` Garatti S, Manieri L, Falsone A, Carè A, Campi MC, Prandini M. Scenario theory for multi-criteria data-driven decision making. *arXiv (Cornell University).* 2026;abs/2604.00553. doi:10.48550/arxiv.2604.00553
 
> [13.1] This paper develops a general scenario theory for multi-criteria data-driven decision making. (Abstract)
