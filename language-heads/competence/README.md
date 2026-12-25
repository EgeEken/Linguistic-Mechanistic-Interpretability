# Turkish baseline review

Read the samples before opening the analysis or the key if you want to rate them blind.

**[Turkish · 36](TR.md) · [English · 12](EN.md) · [French · 12](FR.md)**

Each page pairs the two models' actual continuations for the same passage. The first two prompts of each genre are available in all three languages under the same ID. A and B are shuffled independently for each prompt and language. These outputs are unverified model text. The alternative endings in the [choice task](pairs.tsv) were written separately and were never shown during generation.

## Türkçe değerlendirme

[review.html](review.html) dosyasını GitHub üzerinden indirip tarayıcınızda açın. İnternet bağlantısı gerekmez. Türkçe bölümde 36 başlangıç metni ve 72 devam var. Her devamı kendi başına puanlayın. Uzunluk sınırında yarım kalan son kelimeyi tek başına hata saymayın. İlk kelime, başlangıç metninin sonuna eklenen bir ek de olabilir.

| Ölçüt | 0 | 1 | 2 |
|---|---|---|---|
| Dil bilgisi | Anlaşılmıyor veya ciddi hatalar var | Yerel hatalar var | Doğal ve dil bilgisine uygun |
| Bağlam | Alakasız veya çelişkili | Kısmen uyumlu | Önceki metinle tutarlı |
| İlerleme | Anlamsız veya tamamen tekrarlı | Sınırlı katkı | Anlamlı yeni bilgi veya olay |

Değerlendirilemeyen bir boyut için “—” seçin. Boş yanıtlarda dil bilgisi ve bağlam için “—”, ilerleme için 0 uygundur. Dil değişimini ve tekrarı ayrıca işaretleyin. Bir cümlenin Türkçe olması tek başına bir kalite ölçütü değildir.

“Puanları kaydet” ile JSON dosyanızı indirin. Puanlar dışarı gönderilmez. “Dosyadan yükle” ile daha sonra devam edebilirsiniz. Anahtarı puanlamayı bitirince açın.

## After rating

[Model key](key.csv) · [Gaperon outputs](gaperon.jsonl) · [Qwen outputs](qwen.jsonl) · [Prompts](prompts.tsv)

Join the first two characters of a saved rating ID to language, the next two to prompt ID and the final A or B to the corresponding key column. Fields d0, d1 and d2 are grammar, context and progression. Missing ratings and “—” are not numerical zeros. Unchecked flags can be absent. Preserve the completion counts and missingness alongside any averages.

[Protocol](PROTOCOL.md) · [Results](RESULTS.md) · [Executed notebook](../Competence.ipynb) · [Run instructions](../RUN.md)
