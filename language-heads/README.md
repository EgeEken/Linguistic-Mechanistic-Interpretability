# Language heads in Gaperon

**Turkish baseline review** · [36 blind pairs](competence/TR.md) · [English and French comparisons](competence/README.md) · [Results](competence/RESULTS.md) · [Executed notebook](Competence.ipynb)

The later baseline audit found weak Turkish context tracking. Restrict the intervention conclusions below to teacher-forced prediction.

Do English, French and Turkish rely on the same attention heads? Does a sparse language detector explain the effect of removing those heads?

On 64 new FLORES-200 articles, ablating four heads damaged Turkish prediction about 0.8 nats/token more than English or French after layer controls. The largest interaction involved two block-11 heads. A Turkish period detector affected the next prediction, but clean head restoration did not establish the proposed pathway.

[Follow-up report](REPORT.md) · [Executed notebook](Followup.ipynb) · [Protocol](FOLLOW_PROTOCOL.md) · [Measurements](followup/) · [Next experiments](NOTEBOOK_PLAN.md) · [Run guide](RUN.md)

[Original pilot](PILOT.md) · [Pilot notebook](Gaperon.ipynb) · [Pilot protocol](PROTOCOL.md) · [Literature](LITERATURE.md)
