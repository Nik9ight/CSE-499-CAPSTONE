<!-- PDF page 1 -->

# Research Writing Style Guide

## 01 | Purpose and the shared writing style

**For computer vision and machine learning papers.** Based exclusively on the three papers you supplied. Prepared 15 November 2026.

The central pattern is **problem -> specific limitation -> motivated design -> experimental evidence -> conclusion**. The papers explain a method through its purpose, then return to that purpose when interpreting results. Adopt this argumentative structure, the explicit technical explanations, and the close connection between components and experiments.

### The source papers

- **P1 - Exemplar Guided Deep Neural Network for Spatial Transcriptomics Analysis of Gene Expression Prediction.** File: 1st.pdf. Explains an exemplar-guided prediction framework, its components, and their evaluation.

- **P2 - Synthesized Feature based Few-Shot Class-Incremental Learning on a Mixture of Subspaces.** File: 2nd.pdf. Connects two learning challenges to subspace representations and synthesized features.

- **P3 - Semantic-aware Knowledge Distillation for Few-Shot Class-Incremental Learning.** File: 3rd.pdf. Motivates semantic information and multiple embeddings as parts of an incremental learning method.

All page references below use **PDF page positions**, starting at 1. Each supplied file has 10 pages; the main text concludes on page 8. P2 also displays proceedings page numbers 8661-8670.

### How the guide separates evidence from advice

**Observed pattern** means a recurring feature supported by the supplied papers. **Editorial recommendation** means advice added to make that style clearer, more precise, or easier to apply. It is not presented as something all three papers already do.

Conflicting conventions and inconsistent technical particulars are excluded from the prescriptive style. The guide does not reconcile their scientific claims or use their hyperparameters, results, or wording as defaults for future research. Their overlapping authorship also means these are related examples, not three independent samples of the entire field.

### The voice to aim for

Write as a researcher explaining a testable design decision to a technically informed reader. Be explicit about the task, confident about what was implemented, and precise about what the evidence supports. Use technical terms consistently. Explain unfamiliar mechanisms before compressing them into equations or acronyms.

**Working rule:** Every important component should answer a stated problem, and every important claim should have an identifiable source, experiment, or clearly marked assumption.

Use pages 2-3 to understand the evidence and overall structure; pages 4-11 while drafting; pages 12-14 while revising.

<!-- PDF page 2 -->

## 02 | Evidence behind the guide

These are shared rhetorical habits, not assessments of whether the papers' scientific conclusions are correct.

| Shared pattern | P1 evidence | P2 evidence | P3 evidence | Practical rule |
| --- | --- | --- | --- | --- |
| Task and constraint before solution | Abstract and Introduction, p. 1 | Abstract and Introduction, pp. 1-2 | Abstract and Introduction, pp. 1-2 | Establish what must be predicted or learned and what makes it difficult. |
| Explicit limitations motivate components | Introduction, pp. 1-2 | Introduction, pp. 1-2 | Introduction, p. 2 | Link each proposed mechanism to a named limitation. |
| Contribution summary closes the introduction | Three bullets, p. 2 | Three numbered contributions, p. 2 | Three numbered contributions, p. 2 | End with a short, distinct set of claims the paper will substantiate. |
| Literature grouped by topic | Section 2, p. 2 | Section 2, pp. 2-3 | Section 2, pp. 2-3 | Organize related work by approaches and assumptions. |
| Formal task definition precedes technical detail | Section 3, p. 3 | Section 3.1, p. 3 | Section 3.1, p. 3 | Define inputs, outputs, constraints, and notation early. |
| Modules explained through data flow | Sections 3.1-3.2, pp. 3-6 | Sections 3.2-3.5, pp. 3-7 | Sections 3.2-3.4, pp. 3-6 | State what enters a component, what happens, and what leaves it. |
| Setup before comparison; ablations explain components | Sections 4.1-4.3, pp. 6-8 | Sections 4-4.2, pp. 7-8 | Sections 4.1-4.1.2, pp. 6-8 | Separate the evaluation conditions from the interpretation of results. |
| Conclusion reconnects method and problem | Section 5, p. 8 | Section 5, p. 8 | Section 5, p. 8 | Close with the contribution and what the evaluation establishes. |

### Small, directly measured observations

The abstracts contain approximately **162, 172, and 141 words**, respectively, and **7, 8, and 6 sentences**. Counts use extracted text with line-break hyphenation and ligatures normalized; hyphenated compounds count as one word. These are descriptive counts, not submission limits or full-paper sentence statistics.

All three abstracts are single paragraphs. They describe the task, introduce a method, explain mechanisms, and end with an evaluation claim. None reports a numerical performance score in the abstract. Adding one verified, meaningful result is an **editorial recommendation**, not a shared source habit.

All three use first-person plural for research actions, numbered main sections, technical acronyms, mathematical notation, and numbered citations. These features describe this small corpus; exact typography and reference formatting should follow the chosen venue.

<!-- PDF page 3 -->

## 03 | Plan the argument before drafting

### The recurring paper structure

All three organize the main argument as **Introduction -> Related work -> Method/framework -> Experiments -> Conclusion**. Use this as the starting structure for a method paper. Rename or combine sections when the venue or contribution requires it.

| Section | Reader's question | What the section must deliver |
| --- | --- | --- |
| Abstract | What was done, why, and with what outcome? | A compact version of the complete argument. |
| Introduction | Why is this particular problem worth solving? | Task, concrete gap, proposed response, and contributions. |
| Related work | How does this differ from the closest approaches? | A focused comparison of mechanisms, assumptions, and scope. |
| Method | What exactly does the proposed system do? | Formal setting, intuition, components, objective, training, and inference. |
| Experiments | What evidence supports the claims? | Protocol, comparisons, ablations, and interpretation. |
| Conclusion | What has been established? | A concise answer to the original research problem. |

### Build a claim-to-evidence map

**Editorial recommendation:** Before writing full paragraphs, complete one row for each major contribution. This makes the papers' recurring logic explicit and exposes unsupported promises early.

| Claimed limitation | Proposed response | Evidence needed | Permissible conclusion |
| --- | --- | --- | --- |
| A representation loses useful context | A module integrates relevant context | Matched comparison with and without that module | The module improved the specified metric under the tested protocol. |
| Limited examples make adaptation unstable | A mechanism regularizes or augments adaptation | An ablation plus appropriate variation across runs or tasks | The mechanism reduced the measured instability in this setting. |
| Additional computation may be costly | A more efficient implementation | Runtime or resource measurements under comparable conditions | The measured cost changed by the reported amount. |

The examples above are planning patterns, not findings from the source papers. Replace them with your actual research questions.

### Keep the same chain throughout

Use consistent names for the problem and components in the introduction, method, figures, ablations, and conclusion. A contribution introduced as improved robustness needs a robustness evaluation; a component-removal ablation alone does not establish every form of robustness.

**Drafting recommendation:** Start with the verified method and results, then write the introduction around the contribution you can support. Write the abstract after the main claims have stabilized. This order is advice, not a reconstruction of how the authors wrote their papers.

<!-- PDF page 4 -->

## 04 | Titles and abstracts

### Titles: name the mechanism and the task

**Observed pattern:** All three titles are descriptive noun phrases that identify a technical approach and its application. They avoid questions and conversational hooks. [P1-P3, p. 1]

Use a structure such as **[Mechanism] for [Task]** or **[Task] with [Defining mechanism]**. Put the distinguishing technical idea where a reader can find it quickly. Include a restrictive setting, such as few-shot or incremental, when it changes the problem.

**Editorial recommendation:** Remove generic words that do not distinguish the contribution. Prefer a specific mechanism over adjectives such as powerful, revolutionary, or highly effective. Do not invent an acronym merely to make the title memorable.

### Abstract: a miniature argument

**Observed pattern:** A compact task definition leads to a limitation, a proposed approach, a mechanism explanation, and a closing evaluation statement. The exact allocation of sentences varies. [P1-P3, Abstract, p. 1]

Use these moves in sequence:

1. **Task and setting.** State what the system must learn or predict and under which constraint.

2. **Gap.** Explain the specific weakness motivating this work.

3. **Contribution.** Name the approach and its central idea.

4. **Mechanism.** Explain how its main components address the gap.

5. **Evidence.** Identify the evaluation setting and state the supported outcome.

6. **Scope.** If needed, bound the implication to the tested conditions.

Aim for a readable single paragraph. The source abstracts provide a useful compactness reference, but the venue's word limit takes priority. Do not turn the abstract into an inventory of every layer, loss, dataset statistic, or hyperparameter.

### Adaptable abstract frame

[Task] requires [objective] under [constraint]. Existing approaches [specific limitation], which [consequence]. We propose [method], which [central mechanism]. The method uses [component A] to [function] and [component B] to [complementary function]. We evaluate the approach on [datasets] under [protocol]. It achieves [verified result] relative to [matched baseline], while [relevant qualification]. These findings support [bounded implication].

This is an original drafting frame. Bracketed fields must be replaced with verified information, and unnecessary sentences should be removed.

**Editorial improvement:** Include one decisive numerical comparison when it helps explain the contribution and space allows. State the metric and comparator. Do not call a gain significant unless the intended statistical or practical meaning is justified. Avoid a broad claim of superiority when the result applies only to selected datasets, sessions, or metrics.

<!-- PDF page 5 -->

## 05 | Introductions and contribution statements

### Move from practical need to a precise gap

**Observed pattern:** The introductions start with a practical task, narrow to its constraints, diagnose weaknesses in prior approaches, and explain why the proposed components are relevant. Each ends with three contribution items. [P1-P3, pp. 1-2]

Build the introduction around the following paragraph functions. These are functions, not a mandatory paragraph count.

1. **Define the task and its relevance.** Explain the input, desired output, and practical constraint. Use a concrete scenario if it clarifies the setting.

2. **Locate existing solutions.** Identify the closest approach families and what they already achieve. Cite the claims that depend on prior work.

3. **Expose the gap.** State what fails, when it fails, and why that failure matters. A useful gap is narrower than "existing methods are limited."

4. **Explain the proposed response.** Connect each major design decision to the gap. Give enough intuition to make the architecture seem motivated rather than arbitrary.

5. **Summarize the contributions.** State what is new and what evidence will substantiate it.

### Write an observable limitation

Weak: "Current approaches cannot handle complex scenarios effectively."

Stronger frame: "Methods that [operation] rely on [assumption]. When [condition], this assumption [specific consequence], motivating [required capability]."

The stronger version must be supported by a cited analysis or your own experiment. Do not infer a universal failure from one example. Avoid presenting the absence of your particular component as proof that prior methods cannot work.

### Make contributions distinct and testable

The papers commonly divide their contribution summaries into a framework, a specific mechanism, and empirical evaluation. Follow that division only if it accurately describes your work. A framework bullet and a module bullet must not restate the same contribution.

Original frames:

- "We introduce [approach] for [setting], using [mechanism] to address [specific limitation]."

- "We develop [component], which [operation] under [constraint]."

- "We evaluate [claim] on [benchmarks/protocols] and analyze [component behavior or trade-off] through [experiments]."

Use two or three substantive items if that matches the work. The fact that all three examples use three items is not a reason to invent a third contribution.

**Revision test:** A reader should be able to connect every contribution to a method subsection or a result. Delete promises that the paper never tests. Keep detailed equations and implementation choices for the method section unless a particular detail is necessary to understand the central idea.

<!-- PDF page 6 -->

## 06 | Related work and research positioning

### Organize by the comparison that matters

**Observed pattern:** The papers group prior research by topic, such as incremental learning, exemplar learning, knowledge distillation, or feature generation. They use these groups to position their own design. [P1, Section 2, p. 2; P2-P3, Section 2, pp. 2-3]

Choose categories that explain the closest alternatives to your approach. A section on a technique is useful when it clarifies a design choice; it should not become a general textbook survey detached from the paper's question.

### Use a four-part paragraph

**Approach family -> representative evidence -> relevant limitation or difference -> your position.**

Original frame:

[Family of methods] addresses [problem] through [shared mechanism] [citations]. Representative approaches differ in [important design choice]. Under [specific setting], these methods require [assumption or resource]. Our approach changes [precise element], enabling us to investigate [research question].

Keep the focus on what the cited methods do. Use an author's name when the identity of a specific method matters. Group citations when several papers genuinely support the same proposition. Avoid a long sequence of one-sentence summaries that never develops a comparison.

### Compare on explicit dimensions

Useful dimensions include the information available during training, access to previous examples, use of semantic labels, frozen versus updated parameters, representation space, inference cost, and evaluation protocol. Select only the dimensions relevant to your contribution.

A difference does not automatically establish an improvement. "Our method uses visual clusters" describes a design; "visual clusters improve final-session accuracy" requires experimental evidence. Keep those statements separate.

### Citation discipline

**Observed pattern:** The papers use numbered citations near descriptions of earlier methods, datasets, and borrowed components. **Editorial recommendation:** Verify each attribution against the original source before submission; the supplied papers' reference lists are not a substitute for that check.

Place citations beside the exact claim they support. Identify what you adopt, modify, or compare. Do not imply that a component is original if it is borrowed. Do not carry an old paper's claim of state-of-the-art performance into a new manuscript without reviewing the relevant literature for the new submission.

**Exit test:** The reader should understand the closest prior approaches, the specific distinction of your method, and why that distinction is worth testing. They should not need to infer your novelty from a list of citations.

<!-- PDF page 7 -->

## 07 | Methods: intuition, formulation, and data flow

### State the problem before solving it

**Observed pattern:** Each method section opens with a formal task definition. Component explanations combine prose, mathematical notation, and figures. [P1, Section 3, pp. 3-6; P2, Section 3, pp. 3-7; P3, Section 3, pp. 3-6]

Define the inputs, outputs, training data, test setting, and constraints. In incremental or few-shot work, make the session structure, available classes, stored information, and prediction space explicit. Distinguish information available only during training from information required at inference.

### Give every component a complete explanation

Use **purpose -> input -> operation -> output -> connection to the next stage**. Start with why the component exists, then specify what it computes. Describe the complete data flow somewhere in the method, but do not force the overview into a fixed location; the supplied papers place it differently.

Original frame:

To [purpose], the module receives [input and dimensions]. It applies [operation] to obtain [output]. We define this transformation as [equation]. Here, [new symbols and their meanings]. The resulting representation is passed to [next component] for [function].

### Use equations to remove ambiguity

Introduce the purpose of an equation before displaying it. Define symbols at first use, including indices, dimensions, operators, and trainable parameters when they matter. Explain the effect of the operation afterward. Distinguish a definition, an assumption, a design intuition, and a derived result.

Use one symbol for one concept. Keep names and dimensions consistent across the prose, diagrams, pseudocode, and objective. For a combined loss, identify each term, its role, its weight, and which parameters it updates. Do not present an empirical design intuition as a mathematical guarantee.

### Explain training and inference separately

State what is pretrained, frozen, updated, stored, retrieved, or discarded at each stage. Specify how the final prediction is obtained. If a component exists only during training, say so. If inference requires a memory, reference set, or auxiliary embedding, describe it.

P2 and P3 include algorithms; P1 explains its procedure through prose, equations, and diagrams. Therefore, pseudocode is optional rather than a shared requirement. Add it when it clarifies ordering, repeated sessions, memory updates, or dependencies.

**Editorial check:** A technically competent reader should be able to reconstruct the proposed computation without guessing what a tensor represents or whether a module is trainable. Keep necessary detail; remove repeated explanations that add no new information.

<!-- PDF page 8 -->

## 08 | Experimental setup and main results

### Establish the conditions before claiming an advantage

**Observed pattern:** All three identify datasets, evaluation settings, implementation details, and comparison methods before interpreting the main results. [P1, Section 4, pp. 6-7; P2, Section 4, p. 7; P3, Section 4, pp. 6-7]

Report the dataset version and split, preprocessing, task protocol, metrics and their direction, baselines, architecture, optimization, and relevant hyperparameters. Explain deviations from an adopted protocol. For few-shot or incremental experiments, specify shots, ways, sessions, class order or sampling procedure, and which classes are included in evaluation.

**Editorial additions for stronger reporting:** Explain model selection and validation without using test outcomes for tuning. State the number of runs and what uncertainty summaries represent when available. Report resources and runtime if efficiency is a contribution. These details strengthen the guide; they are not all consistently reported in the source papers.

### Write a results paragraph as an answer

Use **question or comparison -> finding -> numerical evidence -> interpretation -> qualification**. Refer to the relevant table or figure, but do more than announce that it exists.

Original frame:

Table [X] compares [methods] under [protocol]. Our method achieves [score] on [metric], compared with [score] for [baseline]. The improvement is concentrated in [condition or subset]. This result supports [specific interpretation]. Performance remains [limitation or trade-off] in [other condition].

Select the comparisons needed to establish the argument. Do not narrate every cell. Identify whether a score is final-session, average-over-session, base-class, novel-class, or joint performance; these are different claims.

### Keep numerical language exact

If accuracy increases from 68% to 72%, the gain is **4 percentage points**, or approximately **5.9% relative improvement**. These are hypothetical numbers. State which quantity you mean. For error metrics, make clear whether lower is better and whether a change is absolute or relative.

Use "outperforms" only for the named comparator, metric, and setting. A better average does not imply a win in every run or session. A strong result on one dataset does not establish unrestricted generalization.

**Editorial improvement:** Prefer an explicit comparison to "large margin," "superior," or "significantly better." If the result is mixed, report the relevant boundary. Do not import unqualified performance language from the examples simply because it is common in their prose.

<!-- PDF page 9 -->

## 09 | Ablations, interpretation, and conclusions

### Make each ablation answer a design question

**Observed pattern:** Each paper tests important components or settings and explains their relationship to the proposed mechanism. Examples include retrieval choices and model components in P1, subspaces and synthesized features in P2, and losses and embeddings in P3. [P1, Section 4.3, pp. 7-8; P2, Section 4.2, p. 8; P3, Section 4.1.2, pp. 7-8]

For each ablation, state the question, the changed factor, what remains fixed, the measured effect, and the supported interpretation. A removal experiment, a replacement experiment, and a sensitivity sweep answer different questions. Label them accordingly.

Original frame:

To assess [component], we compare the complete model with [controlled variant], holding [conditions] fixed. Removing [component] changes [metric] from [A] to [B]. This supports its contribution to [measured outcome] under this protocol. It does not isolate [uncontrolled factor], which requires [additional test].

Use the final sentence only when the limitation is relevant. Do not add formulaic caveats that obscure a straightforward result.

### Separate measurement from explanation

**Observation:** "Removing the module reduced final-session accuracy."

**Interpretation:** "This result is consistent with the module helping preserve useful information."

**Stronger causal claim:** "The module prevents forgetting." This requires evidence that directly supports that claim; an accuracy difference alone may have several explanations.

For sensitivity experiments, describe the tested range, trend, and selected setting. Say "performed best among the tested settings" when that is what the evidence establishes. Do not imply a universal optimum.

### Close the paper by returning to the question

**Observed pattern:** The conclusions briefly restate the task, central mechanism, and evaluation outcome. They do not introduce a new technical development. [P1-P3, Section 5, p. 8]

Use a compact progression: **what was proposed -> how it addresses the problem -> what the evidence supports -> scope or next question**. Avoid repeating the abstract sentence by sentence.

**Editorial addition:** A clear statement of scope or a relevant limitation improves the conclusion when the paper's claims need qualification. A dedicated limitations section is not a shared feature of these examples. Include one when it helps the argument or is required by the venue.

Do not introduce new results in the conclusion. Link future work to an unresolved limitation or research question rather than ending with a generic promise to improve performance.

<!-- PDF page 10 -->

## 10 | Voice, sentences, paragraphs, and transitions

### Use a direct research voice

**Observed pattern:** The authors frequently use "we" for proposing, defining, implementing, and evaluating. They also make components the grammatical subject and use passive constructions for process descriptions. Their sentences alternate compact statements with longer technical explanations. [P1-P3, Sections 1, 3, and 4]

Use "we" for a decision or action taken by the researchers: "We evaluate the model on..." Use the component as subject for its behavior: "The encoder maps each image to..." Use passive voice when the object or process deserves emphasis: "The backbone is frozen during adaptation." There is no basis here for an all-active or all-passive rule.

### Choose tense by function

The papers mix present and past tense, so this guide does not impose one tense across the manuscript. **Editorial recommendation:** Use present tense for definitions, equations, figures, and the described system's behavior; use past tense for a particular completed procedure or observation when appropriate. Use present perfect for a continuing body of prior work only when that meaning is intended.

### Give each sentence one main job

Keep the main subject and verb close. Attach qualifications to the claim they limit. Split a sentence when it tries to state a motivation, list components, define notation, and interpret results at once. Longer sentences are useful for a tightly connected comparison or mechanism, but complexity should follow the idea rather than signal formality.

As an editing heuristic, inspect sentences longer than roughly 30-35 words. This is an editorial prompt, not a measured limit from the papers. Do not shorten a necessary technical explanation into disconnected fragments merely to meet a count.

### Build paragraphs around one question

Start with the claim, purpose, or topic. Develop it with a mechanism or evidence. End with its implication or the next logical step. Repeat a key technical term when needed for continuity; unnecessary synonym changes can make one component appear to be several different things.

| Logical relationship | Useful wording | Use it when |
| --- | --- | --- |
| Contrast | however; in contrast; whereas | Two claims, conditions, or approaches differ. |
| Purpose | to address this issue; to estimate; to evaluate | A specific action serves a stated goal. |
| Detail | specifically; for example | The next statement narrows or illustrates the previous one. |
| Consequence | therefore; consequently | The stated premises justify the consequence. |
| Sequence | first; then; finally | The order matters to the procedure. |

These are functional choices, not phrases to insert mechanically. Replace vague "this" or "it" with the relevant noun when the referent is unclear. Remove repeated "note that" and "it can be seen that" when the following fact can be stated directly.

<!-- PDF page 11 -->

## 11 | Terminology, figures, tables, and citations

### Define once, then stay consistent

**Observed pattern:** The papers introduce domain terms, method names, acronyms, and symbols, then use them throughout technical explanations. They connect claims to numbered figures and tables. [P1-P3, Abstract and Sections 3-4]

Define an uncommon acronym at first use. Because the abstract stands alone, define it again in the main text when needed. Avoid acronyms used only once or twice. Maintain a short terminology sheet listing the chosen spelling, capitalization, symbol, and meaning of every central component.

Distinguish terms that encode different objects: image versus feature, class versus task, similarity versus distance, training data versus stored prototype, and input label versus predicted label. Do not vary these for stylistic elegance.

### Treat figures as part of the explanation

**Observed pattern:** Each paper includes a first-page conceptual illustration and later architecture diagrams. Captions explain what the components or panels mean. [P1-P3, Figure 1, p. 1; P1, Figure 2, p. 3; P2, Figure 2, p. 4; P3, Figure 5, p. 6]

Use a conceptual figure when it clarifies the task or key difference. Use an architecture figure to show data flow, trainable components, and stage boundaries. Keep component names and symbols identical to those in the method section. A first-page figure is an observed design choice, not a requirement for every paper.

### Write informative captions

Original architecture frame: "Overview of [method]. [Input] passes through [stages] to produce [output]. [Visual convention] indicates [meaning]. [Component] is used only during [stage]."

Original results frame: "[Metric] on [dataset] under [protocol]. Panels (a)-(c) show [conditions]. [Higher/lower] is better. [Markers, shading, and error bars] denote [definitions]."

Include enough context to understand the visual independently, but avoid reproducing an entire method subsection. If a caption makes a claim about a result, the displayed evidence must support it.

### Make tables and references unambiguous

State metric units, scale factors, direction, evaluation setting, and the meaning of missing entries. Define any highlighting rule and apply it to the correct comparison group. Report uncertainty labels precisely; standard deviation and confidence interval are not interchangeable.

Cite borrowed architectures, datasets, protocols, metrics when needed, and comparison methods. Check reference metadata and every figure, table, equation, and section pointer. Follow the target venue for column layout, fonts, capitalization, reference style, and caption placement. Publisher formatting is not a personal writing habit.

<!-- PDF page 12 -->

## 12 | Original examples: applying the shared style

All examples on this page are newly written demonstrations. They are not quotations or results from the supplied papers. Numerical values are hypothetical and must never be copied into a research report as evidence.

### 1. Turn a broad promise into a defined contribution

**Before:** "We propose a very powerful framework that solves the challenging problem and achieves outstanding performance."

**After:** "We propose a representation module for few-shot class-incremental learning. The module combines information from related base classes to support adaptation when only a few labeled examples are available."

**Why it works:** The revision identifies the task, mechanism, and intended purpose without claiming an untested outcome.

### 2. Connect a module to the computation

**Before:** "An attention mechanism is used for obtaining better features."

**After:** "The attention module assigns a weight to each candidate representation and computes their weighted sum. This combined representation is passed to the prediction head. We test the contribution of learned weights against uniform averaging in the ablation study."

**Why it works:** The reader can follow the operation and see how its proposed benefit will be evaluated.

### 3. Report a result with a clear boundary

**Before:** "As can be seen, our method significantly outperforms all existing approaches by a large margin."

**After:** "Under the same 5-way 5-shot protocol, the method achieved 72% final-session accuracy, compared with 68% for the baseline in Table X. This is a gain of 4 percentage points. Base-session accuracy was unchanged, so the observed advantage was specific to the later evaluation."

**Why it works:** The revision names the protocol, comparator, metric, magnitude, and scope. Statistical significance would require a separate justified statement.

### 4. Explain an ablation without overstating causality

**Before:** "The ablation proves that the module completely prevents forgetting."

**After:** "Removing the module reduced final-session accuracy from 72% to 69% while leaving the remaining training settings fixed. This supports the module's contribution to performance under this protocol. A separate analysis of base-class retention is needed to assess its effect on forgetting."

**Why it works:** The measured result and the proposed explanation remain distinguishable.

### 5. Replace awkward phrasing with precise verbs

| Less precise wording | Clearer alternative |
| --- | --- |
| make use of an encoder | use an encoder |
| do the prediction of labels | predict labels |
| the framework composes of three modules | the framework comprises three modules |
| this proves the generalization ability | this supports generalization under the tested setting |
| our proposed method has better performance | our method achieves [metric] compared with [baseline] |

<!-- PDF page 13 -->

## 13 | Revision checklist

Use this checklist after the draft is complete. Revise the argument before polishing individual words.

### Pass 1: Argument and structure

- [ ] The title names the task and distinguishing mechanism.

- [ ] The abstract contains the task, gap, approach, mechanism, and supported outcome.

- [ ] The introduction identifies a concrete limitation under explicit conditions.

- [ ] Each contribution is distinct and maps to a method explanation or experiment.

- [ ] Related work explains the closest alternatives and the precise difference.

- [ ] The conclusion answers the research question without adding new results.

### Pass 2: Technical explanation

- [ ] Inputs, outputs, assumptions, and available information are explicit.

- [ ] Every major component has a purpose, operation, input, and output.

- [ ] Symbols, dimensions, component names, and loss weights agree across the paper.

- [ ] Training, inference, frozen parameters, updated parameters, and memory are distinguished.

- [ ] Equations are introduced and explained; intuitions are not presented as proofs.

- [ ] Figures and algorithms agree with the described computation.

### Pass 3: Evidence and claim strength

- [ ] Dataset splits, evaluation protocols, metrics, and model selection are clear.

- [ ] Comparisons account for relevant differences in data, backbone, and resources.

- [ ] Each main claim points to appropriate evidence.

- [ ] Each ablation states what changed and what was held fixed.

- [ ] Numerical statements match the tables, figures, and underlying records.

- [ ] Percentages and percentage-point differences are correctly distinguished.

- [ ] Uncertainty and statistical significance are described only when justified.

- [ ] Exceptions and relevant limitations appear wherever they affect the claim.

### Pass 4: Language and presentation

- [ ] Each paragraph has one main purpose and a clear opening.

- [ ] Pronouns have clear referents; technical terms do not drift.

- [ ] Long sentences remain readable and contain one main line of reasoning.

- [ ] Tense follows the function of the sentence; changes are intentional.

- [ ] Inflated adjectives and repetitive signposting have been removed.

- [ ] Acronyms are defined and necessary.

- [ ] Captions define panels, conditions, units, and visual conventions.

- [ ] References and internal pointers have been checked.

- [ ] Venue instructions have been applied to the final manuscript.

**Final reading test:** Read the title, abstract, contribution statements, main result captions, and conclusion together. They should describe the same contribution at the same level of certainty. Then read the method and ablations together: every claimed mechanism should be explained and appropriately tested.

<!-- PDF page 14 -->

## 14 | A reusable writing brief

Use this brief when drafting yourself, briefing a collaborator, or requesting an AI-assisted revision. Supply the actual study information with it.

Write for a technically informed computer vision and machine learning audience. Use the shared rhetorical style of the three reference papers: define the task and constraint, identify a concrete limitation, motivate the proposed mechanism, explain the computation, and evaluate the relevant claims.

Use a direct research voice. Use first-person plural for researcher actions and decisions when appropriate, and component names for system behavior. Keep terminology stable. Choose tense by function. Explain a component's purpose, input, operation, output, and connection to the next stage. Introduce and define notation before relying on it.

Organize the main argument around introduction, related work, method, experiments, and conclusion unless the venue or contribution requires another structure. End the introduction with a short set of distinct, testable contributions. Group related work by meaningful approaches or assumptions. Explain the evaluation protocol before interpreting results.

Make results specific to the metric, comparator, and tested setting. Connect ablations to design questions. Distinguish an observed result from an explanation of why it occurred. Use exact numerical language and qualify claims where necessary.

Preserve the supplied facts, citations, mathematical meaning, and uncertainty. Do not invent results, datasets, references, implementation details, novelty, or statistical significance. Mark missing information as [TO VERIFY] in a working draft. Resolve these markers before submission.

Do not copy distinctive wording, factual claims, or inconsistent conventions from the reference papers. Retain their clear problem-to-method-to-evidence structure while correcting awkward grammar, inflated claims, and unnecessary repetition. Follow the specified venue requirements for formatting and length.

### Information to provide for each new paper

- **Audience and venue:** intended readers, submission format, and length limit.

- **Task and scope:** inputs, outputs, constraints, assumptions, and research question.

- **Closest work:** verified references and precise distinctions.

- **Method:** components, data flow, objectives, training, and inference.

- **Evidence:** datasets, protocols, baselines, verified results, uncertainty, and ablations.

- **Boundaries:** limitations, unsuccessful settings, trade-offs, and unresolved questions.

### The compact style rule

**Name the problem precisely. Explain why the design follows from it. Show what the evidence establishes. Keep every conclusion within that evidence.**

This guide is a synthesis of the supplied papers' writing patterns, not a verification of their science or a substitute for the requirements of a particular venue.
