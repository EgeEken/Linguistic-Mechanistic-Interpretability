# Which attention heads help a language continue?

Do French, English and Turkish predictions depend on the same Gaperon heads? Do edits to language-selective sparse features alter prediction? Test mean activation patches and matched ablations on aligned FLORES-200 contexts. Compare language preference with ordinary prediction loss.

[Protocol](PROTOCOL.md) · [Literature](LITERATURE.md) · [Notebook](Gaperon.ipynb) · [Results](REPORT.md) · [Replication plan](NOTEBOOK_PLAN.md) · [Run guide](RUN.md)

The same four-head patch improved target-token prediction in all three languages. Zeroing those heads hurt subsequent Turkish prediction most. See the [paired estimates](results/summary.csv) and [papers](LITERATURE.md).
