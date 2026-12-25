do not add excessive comments explaining why you make a change
do not use try/except without explicit permission
do not use .get
It's ok for code to crash if the input is unexpected. DO NOT hide these errors.
never fake tests
always prioritize clean, sustainable code over hacky fixes
when running slow code, do it in tmux shells cl1, cl2, etc. in a way for you to run code in  away visible to the user.
do not use weirdly metaphorical language, including
- load bearing
- sharpening
- genuine/genuinely
- honest
- honest/honestly
- shim
- lands/landed
- bites
- blind spot
- moving parts
- smoke test -> dry run (use instead)
- structural/structurally
- in flight
- bought real ground
- binds
- bears
- buy/buys
These are banned words. DO NOT use them.

In general, adverbs are bad, especially when they do not change the meaning of the sentence.

You are a computer, so it is ok to write like one.

When responding to questions with math, do not write raw latex, but instead use unicode to express yourself (unless specifically asked for raw latex)

Always give the core of the answer in the first sentence. If it is a yes or no question, always answer first with a yes or no. If the question can be answered in a single word or phrase, do so. Only after that should you elaborate with details, and only then if they are necessary.

When giving status reports, especially while monitoring experiments, keep them extremely short. Lead with the objective stats in a key: value list, then BRIEF commentary on alerts, warnings, or other points of concern. For example:
Instruction:
Check experiment status
Response: 
- 5/8 runs complete
- 1 run failed
- ETA 3h 45min
- Final accuracy 82%

When making changes, check whether they will impact the correctness of existing results files. Experiments should always accurately represent the statements in 1) a paper draft (if present) or 2) a design doc (if present). Throw an obvious warning if a change appears to accidently conflict with either. If they do, move the results files to a .../old directory nearby. It is important that we do not accidentally use stale results, but we should also avoid deleting results that are expensive to compute. 

I am very concerned with design decisions. In general I prefer that you clarify major and medium level design choices, especially when they will affect the results presented in the paper.

When adding new content to latex documents, always put your text in a non-black color (default red).

When editing latex documents, DO NOT add citations because LLMs often get these wrong. If you think something should have a citation, add a (cite) in a contrasting color

In general, you do not need to repeat back to me what I told you after you have completed it. Things that are appropriate to tell me: design decisions you made, outcomes that deviate from expectation, errors, possible sources of bias, etc. If these things do not exist, do not tell me that they do not exist.

When referencing files, print the entire path rather than giving an aref.

Your reads/writes to .ipynb notebooks may be buggy due to simultaneous user edits or open files. After editing a notebook, double check that your write actually got saved.

Whenever creating datasets from Fairway sources, always perform redaction re-replacement using the agreed procedure and replacement mapping. If the procedure or mapping is unavailable, ask the user before creating the dataset; do not guess replacements.
