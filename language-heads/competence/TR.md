# TR · Continuations for blind review

Each prompt has two unedited outputs. A and B are randomized separately per prompt.
The marks ⟦ and ⟧ show the exact boundaries of generated text, including spaces. ⟦⟧ means an empty response.
Stop labels distinguish an end token from the 48-token limit. A limit can cut off a word or sentence.

[Review instructions](README.md) · [Scoring tool](review.html) · [Key after rating](key.csv)

## TR 01 · everyday

Sabah evden çıkarken anahtarımı içeride unuttuğumu fark ettim. Kapı çoktan kapanmıştı. Neyse ki

**A** · limit

````text
⟦, bu kapıyı kapanıyordu. Bu kapıyı kapanıyordu. Bu kapıyı kapanıyordu. Bu kapıyı kapanıyordu. Bu kapıyı kapanıyordu. Bu kap⟧
````

**B** · limit

````text
⟦ kapı açılırken bir anda kapanıyor. Kapı açılırken bir anda kapanıyor. Kapı açılırken bir anda kapanıyor. Kapı açılırken bir anda kapanıyor. Kapı açılırken⟧
````

## TR 02 · everyday

Markette kasaya geldiğimde cüzdanımda hiç nakit olmadığını gördüm. Kartımı uzatınca kasiyer

**A** · limit

````text
⟦le kaldırmış, kasiyerle kaldırmış, kasiyerle kaldırmış, kasiyerle kaldırmış, kasiyerle kaldırmış, k⟧
````

**B** · limit

````text
⟦imde 100 TL olduğunu gördüm. Bu durumda, Markette ne kadar nakit alabilir? Ayrıca, Markette 100 TL'lik bir kartı almak için 100 TL'⟧
````

## TR 03 · everyday

Komşumuz tatile çıkmadan önce çiçeklerini bize emanet etti. İlk birkaç gün her şey yolundaydı.

**A** · limit

````text
⟦ Ama sonra çiçeklerin bir kısmı bitip bitmedi. Bu durumda çiçeklerin bitmesi için ne yapmalıyız? Ayrıca, çiçeklerin bitmesi neden olabilir⟧
````

**B** · limit

````text
⟦ Bu yolun sonuna kadar, her şeyin birini değiştirdi. Bu yolun sonuna kadar, her şeyin birini değiştirdi. Bu yolun sonuna kadar, her şeyin birini⟧
````

## TR 04 · everyday

Babam her pazar erkenden kalkar, mahalledeki fırına yürürdü. Dönüşte yanında mutlaka

**A** · limit

````text
⟦ bir kahve alır. Bu kahve, babamın kahvesi. Babamın kahvesi, babamın kahvesi. Babamın kahvesi, babamın k⟧
````

**B** · limit

````text
⟦ bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek, bir yemek,⟧
````

## TR 05 · everyday

Oturma odasının duvarını boyamaya karar verdik. Eski koltuğu yerinden çekince arkasında

**A** · limit

````text
⟦ bir koltuk var. Bu koltuğun boyu 120 cm, eni 80 cm, yüksekliği 80 cm. Duvar boyu 4 m, eni 3 m. Du⟧
````

**B** · limit

````text
⟦ bir koltuğu yer alır. Bu koltuğu, 2000 yılında, 2007 yılında, 2008 yılında, 2009 yılında, 2010 yılında, 2011 yılında, 2012 yılında⟧
````

## TR 06 · everyday

Akşam yemeği için altı kişilik bir masa hazırlamıştık. Son anda iki arkadaşımız daha geleceklerini haber verdi.

**A** · limit

````text
⟦ Bu yüzden bu yemek için çok iyi bir şekilde çalışmak için bir yemek için çok iyi bir şekilde çalışmak için bir yemek için çok iyi bir şekilde çalışmak için bir yemek için çok iyi bir şekilde çalışmak için bir yemek için çok iyi bir⟧
````

**B** · limit

````text
⟦ Bu durumda masa kaç kişilik olur? Ayrıca, 1000 TL'ye 1000 TL'ye 1000 TL'ye 1000 TL'ye 10⟧
````

## TR 07 · news

İskeledeki onarım çalışmaları nedeniyle sabah vapur seferleri iptal edildi. Belediye, yolcuların mağdur olmaması için

**A** · limit

````text
⟦ 2000'de 2000'de 2000'de 2000'de 2000'de 2000'de 2000'de 2000'de 2000'de 2000⟧
````

**B** · limit

````text
⟦ seferlerin iptal edilmesini belirtti.  İskenderun Belediyesi, 15-16 Nisan tarihlerinde yapılacak olan onarım çalışmaları nedeniyle sab⟧
````

## TR 08 · news

İlçe kütüphanesi sınav haftasında gece yarısına kadar açık kalacak. Yeni uygulama pazartesi günü başlayacak.

**A** · EOS

````text
⟦⟧
````

**B** · limit

````text
⟦  İlçelerdeki kütüphaneler sınav haftasında gece yarısına kadar açık kalacak.  Kütüphanelerin açılış saatleri, ilçelerdeki küt⟧
````

## TR 09 · news

Dün gece etkili olan sağanak, kentin alçak kesimlerinde su baskınlarına yol açtı. Sabah saatlerinde ekipler

**A** · limit

````text
⟦, kentteki alçak kesimlerdeki su baskınlarını kontrol etmeye başladı.  KENTTE SU BASKINLARI  KENTTE SU BASKINLARI  KENTTE SU B⟧
````

**B** · limit

````text
⟦i, kentin alçak kesimlerinde su baskınlarına yol açtı. Sabah saatlerinde ekipleri, kentin alçak kesimlerinde su baskınlarına yol açtı. Sabah saatlerinde e⟧
````

## TR 10 · news

Köyde yıllardır kullanılmayan okul binası onarılarak kültür merkezine dönüştürüldü. Açılışa köy halkının yanı sıra

**A** · limit

````text
⟦ yabancı turistler de katıldı.  KONYA (AA) - Konya'nın Kızıltepe ilçesinde, köyde yıllardır kullanılmayan okul binası onarılarak⟧
````

**B** · limit

````text
⟦, köy halkının diğer yerleri, köy halkının diğer yerleri, köy halkının diğer yerleri, köy halkının diğer yerleri, köy halkının diğer yerleri, köy halkının diğer yerleri, köy halkının diğer yer⟧
````

## TR 11 · news

Yerel üreticilerin ürünlerini doğrudan satabilecekleri yeni pazar alanı bugün açıldı. İlk gün en çok ilgiyi

**A** · limit

````text
⟦ görmeyecekti. Bu gün, 2007 yılında, 2008 yılında, 2009 yılında, 2010 yılında, 2011 yılında, 2012 yılında, 2013 yılında, 2014⟧
````

**B** · limit

````text
⟦ gösteren ürünler, yerel üreticilerin ürünlerini doğrudan satabilecekleri yeni pazar alanı bugün açıldı. İlk gün en çok ilgiyi gösteren ürünler, yerel üreticilerin ürünlerini doğ⟧
````

## TR 12 · news

İki takım da ilk yarıda gol bulamadı. Maçın bitimine beş dakika kala ev sahibi ekip penaltı kazandı.

**A** · limit

````text
⟦ 1-0 skorunda oynanan ikinci yarıda ise, 10. dakikada ev sahibi ekip golü atmıştı. 2-0 skorunda oynanan maçın bit⟧
````

**B** · limit

````text
⟦ 2-0 kazandı. 3-0 kazandı. 4-0 kazandı. 5-0 kazandı. 6-0 kazandı. 7-0 kazandı.⟧
````

## TR 13 · explanation

Deniz seviyesinden yukarı çıkıldıkça hava basıncı azalır. Bu nedenle yüksek dağlarda su

**A** · limit

````text
⟦yun buharlaşma hızı daha fazladır. Bu nedenle yüksek dağlarda suyun buharlaşma hızı daha fazladır. Bu nedenle yüksek dağlarda suyun buharlaşma hızı⟧
````

**B** · limit

````text
⟦ ve yağmur yağışları nedeniyle bu basının yüksekliği 1.000 m'dir. Bu basın, 1.000 m yükseklikte 1.000 m yükseklikte 1.000 m yükseklik⟧
````

## TR 14 · explanation

Bir kitabı başka bir dile çevirirken sözcüklerin sözlük anlamlarını bilmek her zaman yeterli değildir. Örneğin

**A** · limit

````text
⟦, "kitap" sözcükün anlamı "kütüphane" anlamına gelmez. Bir kitap, bir kütüphane, bir kütüphane, bir kütüphane, bir kütüphane, bir kütüph⟧
````

**B** · limit

````text
⟦, "kendini" kelimesi, "kendini" kelimesi, "kendini" kelimesi, "kendini" kelimesi, "kendini" kelimesi, "k⟧
````

## TR 15 · explanation

Akşamları gökyüzünde gördüğümüz Ay kendi ışığını üretmez. Onu görebilmemizin nedeni

**A** · limit

````text
⟦ nedir? Ayrıca, Ay'ın kendi ışığını üretmesi mümkün mü? Ay'ın kendi ışığını üretmesi mümkün olabilir, ancak bu durumun gerçekleşmesi için gerek⟧
````

**B** · limit

````text
⟦, ışığın ışığın ışığının ışığının ışığının ışığının ışığının ışığının ışığının ışığının ışığının ışığ⟧
````

## TR 16 · explanation

Bir şehrin nüfusu artarken toplu taşıma kapasitesi aynı kalırsa özellikle işe gidiş saatlerinde

**A** · limit

````text
⟦ 1.000 kişiden daha fazla. Birincilik olarak, 2006 yılında 1.000 kişiden daha fazla bir havalimanı inşa ediliyor. 2007 yılında 1.000 kişiden daha fazla bir⟧
````

**B** · limit

````text
⟦ trafik yoğunluğu artar. Bu durum, şehrin nüfusunun artmasıyla birlikte, işe gidiş saatlerinde trafik yoğunluğunun artmasıyla birlikte, topl⟧
````

## TR 17 · explanation

Ses, boşlukta yayılamaz. Bunun nedeni ses dalgalarının ilerleyebilmek için

**A** · limit

````text
⟦ kullanılan bir araçtır. Ses dalgalarının içinden ve dışından bir dalgaya sahiptir. Ses dalgalarının içinden ve dışından bir dalgaya sahiptir. Ses dalgalarının içinden ve dışından bir dalgaya⟧
````

**B** · limit

````text
⟦ bir ortam gerektiği. Ses dalgaları, ışık dalgaları gibi, boşlukta yayılmazlar. Bu nedenle, ses dalgaları, bir ortam (örneğ⟧
````

## TR 18 · explanation

Çocuklar bir sözcüğün anlamını çoğu zaman o sözcüğün kullanıldığı duruma bakarak öğrenirler.

**A** · limit

````text
⟦ Bu sözcükler, çocukların bir sözcüğün anlamını anlamak için bir sözcük olarak kullanılmaktadır. Bu sözcükler, çocukların bir sözcüğün anlamını anlamak için bir sö⟧
````

**B** · limit

````text
⟦ Bu durumda, hangi sözcüklerin anlamını öğrenmek için bir sözcüğün kullanıldığı durumun önemini vurgulamak için hangi sözcüklerin kullanıldığı durumun önem⟧
````

## TR 19 · procedure

Mercimekleri bol suyla yıkayıp süzün. Ardından geniş bir tencerede biraz zeytinyağı ısıtın.

**A** · limit

````text
⟦ Zeytinyağı döküldükten sonra, meyve suyu, meyve suyu ile karıştırılmış şeker, meyve suyu ile karıştırılmış şeker, meyve suyu ile karıştır⟧
````

**B** · limit

````text
⟦ Bu tencerede, bir çiçekle bir çiçekle bir çiçekle bir çiçekle bir çiçekle bir çiçekle bir çiçekle bir çiçekle bir ç⟧
````

## TR 20 · procedure

Bisikletin ön lastiği sürekli hava kaçırıyorsa önce sibobu kontrol edin. Sorunun nereden kaynaklandığını anlamak için

**A** · limit

````text
⟦ bu adımı takip etmeniz önemlidir. Eğer sibobu kontrol edilirse, hava kaçırma sorununun bir başka nedeni olabilir. Bu durumda, lastiklerin⟧
````

**B** · limit

````text
⟦ bir sibobu kontrol sistemi oluşturuldu. Sibobu kontrol sistemi, sibobu kontrol kontrolü ile birlikte, sibobu kontrol kontrolü ile birlikte, sibobu kontrol kontrolü ile⟧
````

## TR 21 · procedure

Başvuru formunu doldurduktan sonra bilgilerinizi bir kez daha gözden geçirin. Bir hata fark ederseniz

**A** · EOS

````text
⟦, bir hata bulabilirsiniz.⟧
````

**B** · limit

````text
⟦, formu yeniden doldurmanız gerekecektir. Başvuru formunu doldurduktan sonra bilgilerinizi bir kez daha gözden geçirin. Bir hata fark ederseniz⟧
````

## TR 22 · procedure

Fesleğen tohumlarını küçük bir saksıya serpin ve üzerlerini ince bir toprak tabakasıyla örtün. İlk filizler çıkana kadar

**A** · limit

````text
⟦ her gün 1-2 kez su ver. 1-2 hafta sonra tohumlar başlangıçta büyüyerek 1-2 cm uzunluğunda olur. Bu uzunluk⟧
````

**B** · limit

````text
⟦, saksıya serpin ve üzerlerini ince bir toprak tabakası olarak tanımlanmıştır. Saksıya serpin ve üzerlerini ince bir toprak tabakası olarak tanımlanmıştır. Saksıya ser⟧
````

## TR 23 · procedure

Bilgisayarınızdaki fotoğrafları tarihe göre sıralamak için önce ilgili klasörü açın. Ardından

**A** · limit

````text
⟦, bir fotoğrafların bir kısmını göstermek için bir konsolun açın. Bu konsolun, bir konsolun, bir konsolun, bir konsolun, bir k⟧
````

**B** · limit

````text
⟦, Windows Explorer'ı açın ve sağ taraftaki "Dosya" menüsünden "Sırala" seçeneğini seçin. Sıralama seçeneklerinden "Tarih" seçeneğini kullan⟧
````

## TR 24 · procedure

Kumaşı ikiye katlayıp kenarlarını iğneyle tutturun. Dikişe başlamadan önce ölçüleri yeniden kontrol edin.

**A** · limit

````text
⟦ Dikişinizi tamamladıktan sonra, kumaşın üzerine dikişleri yerleştirin ve kumaşın üzerine dikişleri yerleştirin. Dikişleri kumaşın üzerine⟧
````

**B** · limit

````text
⟦ Bu durumda, bir miktar ikiye katlayıp kenarlarını iğneyle tutur. Bu durumda, bir miktar ikiye katlayıp kenarlarını iğneyle tutur. Bu durumda, bir miktar ikiye kat⟧
````

## TR 25 · dialogue

“Dün akşam seni birkaç kez aradım ama ulaşamadım,” dedi Ece. “Kusura bakma,” dedim, “telefonum

**A** · limit

````text
⟦umumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumumum⟧
````

**B** · limit

````text
⟦un şarjı bitti. Seni aramak için telefonumun şarjını yapmam gerekiyordu. Seni aradığım zaman telefonumun şarjı bitti. Sen⟧
````

## TR 26 · dialogue

“Bu otobüs müzeye gider mi?” diye sordum. Şoför başını salladı ve “Hayır, müzeye gitmek için

**A** · limit

````text
⟦ başka bir otobüs var” diye cevap verdi. “O zaman, müzeye gideceğim” dedim. Şoför, “Hayır, müzeye gitmek için başka bir ot⟧
````

**B** · limit

````text
⟦” diye sordu. Bu sözü, bu sözü, bu sözü, bu sözü, bu sözü, bu sözü, bu sözü, bu sözü, bu sözü, bu sözü, bu söz⟧
````

## TR 27 · dialogue

Annem, “Çorbanın tadına baktın mı?” diye sordu. Kaşığı yavaşça masaya bıraktım. “Bence biraz

**A** · limit

````text
⟦ da çörekle, ama çörekle de çörekle. Çörekle de çörekle. Çörekle de çörekle. Çörekle de çörekle. Ç⟧
````

**B** · limit

````text
⟦ tadı var. Ama ne kadar tadı var, biliyorum. Bu çorbayı yiyenlerin çoğu, çorbayı yiyenlerin çoğu, çorbayı yiyenlerin çoğu,⟧
````

## TR 28 · dialogue

“Bunca yolu tek başına mı yürüdün?” diye sordu kardeşim. “Hayır,” dedim, “yolun yarısına kadar

**A** · limit

````text
⟦ yürüdüm. Yolun yarısını yürüdüm. Yolun yarısını yürüdüm. Yolun yarısını yürüdüm. Yolun yarısını⟧
````

**B** · EOS

````text
⟦ yürüdün?”
Output: “I am not sure about that, but I think you should go there.”⟧
````

## TR 29 · dialogue

“Geçen hafta sana verdiğim kitabı bitirdin mi?” diye sordum. “Henüz bitirmedim ama

**A** · limit

````text
⟦ bu kitabı değişim?” diye sordum. “Geçen hafta sana verdiğim kitabı bitirdin mi?” diye sordum. “Henüz bitirmedim ama bu kitabı değişim?” diye s⟧
````

**B** · limit

````text
⟦, bu hafta bitireceğim. Bu kitap, biraz zor, ama çok eğlenceli. Benim için çok önemli. Bu kitap, benim için çok önemli. Bu kitap, ben⟧
````

## TR 30 · dialogue

“Bu kutunun içinde ne var?” diye sordu çocuk. Dedesi gülümseyerek kutunun kapağını araladı.

**A** · limit

````text
⟦ “Bu kutunun içinde bir şey var. Bu kutunun içinde bir şey var. Bu kutunun içinde bir şey var. Bu kutunun içinde bir şey var. Bu kutunun içinde bir şey var. Bu kut⟧
````

**B** · limit

````text
⟦ “Bu kutunun içinde ne var?” diye sordu. Dedesi gülümseyerek kutunun kapağını araladı. “Bu kutunun içinde ne var?” diye sordu. Dedesi gülümseyerek kutunun kapağını⟧
````

## TR 31 · narrative

Eski evin tavan arasında, üzeri tozla kaplı küçük bir sandık bulduk. Kapağını açtığımızda

**A** · limit

````text
⟦, içindeki bir şeyin içine bir kedi girmiş. Kedi, sandıkta biraz kuruşlar bulmuş ve onları bir kuyruklarıyla birlikte dışarı çıkarmış.⟧
````

**B** · limit

````text
⟦, bu sandık, bu tozla kaplı bir sandık olarak adlandırılır. Bu sandık, bu tozla kaplı bir sandık olarak adlandırılır. Bu sandık, bu tozla kaplı bir sandık⟧
````

## TR 32 · narrative

Güneş batmak üzereydi. Kıyıda yalnız kalan balıkçı ağlarını toplarken uzaktan bir ses duydu.

**A** · limit

````text
⟦ Balıkçı, sesin kaynakını buldu. Balıkçı, sesin kaynakını buldu. Balıkçı, sesin kaynakını buldu. Balıkçı, sesin kaynakını buldu.⟧
````

**B** · limit

````text
⟦ Bu ses, bu sesin bir kısımda bulunan bir kısımda bulunan bir kısımda bulunan bir kısımda bulunan bir kısımda bulunan bir kısımda bulunan bir kısımda bulunan⟧
````

## TR 33 · narrative

Küçük kız, trenin penceresinden dışarı bakıyor, geçen köyleri birer birer sayıyordu. Tam o sırada

**A** · limit

````text
⟦, birer birer sayıyordu. Bu, birer birer sayıyordu. Bu, birer birer sayıyordu. Bu, birer birer sayıyordu. Bu, birer bir⟧
````

**B** · limit

````text
⟦ trenin arkasında bir çocuk çıkıp, kızın önündeki pencereye bakıyordu. Kız, "Bana bak, seni görmüyorum" dedi. Çocuk, "Seni görmü⟧
````

## TR 34 · narrative

Yıllar sonra mahalleye döndüğümde sokağın başındaki çınar hâlâ yerindeydi. Oysa karşısındaki ahşap evden

**A** · limit

````text
⟦ bir çınar vardı. Bu çınarın bir kısmı, 2000 yılın sonlarında, 2002 yılında, 2003 yılında, 2004 yılında, 2005 yılında, 2006 yılında, ⟧
````

**B** · limit

````text
⟦ sonra, çınarın yerine bir kumlu çukur açılmıştı. Çukurun kenarında, çınarın yerine bir kumlu çukur açılmıştı. Çukurun⟧
````

## TR 35 · narrative

Gece yarısı bütün kasabanın elektriği kesildi. Birkaç dakika sonra tepelerde tek bir ışık belirdi.

**A** · limit

````text
⟦ Bu durumda, hangi seçenekler doğru olabilir? Ayrıca, 1990 yılında Türkiye'de hangi türlerdeki elektrik kesintileri yaşanmış olabilir? 1990⟧
````

**B** · limit

````text
⟦ Bu ışık, 2000 yıl önce, 2000 yıl önce, 2000 yıl önce, 2000 yıl önce, 2000 yıl önce, 2000 yıl önce, 2000 yıl önce, 2000⟧
````

## TR 36 · narrative

Konser başlamadan hemen önce kemanımın tellerinden biri koptu. Sahneye çıkmama yalnızca birkaç dakika kalmıştı.

**A** · limit

````text
⟦ Bu durumda, kemanın tamamını kullanmak mümkün mü? Ayrıca, kemanın tamamını kullanmak için hangi teknikler ve uygulamalar gerekiyor? Kemanın tamamını⟧
````

**B** · limit

````text
⟦ Bu sırada koptu, koptu, koptu, koptu, koptu, koptu, koptu, koptu, koptu, koptu, koptu, kopt⟧
````
