# Negatives audit (LLM-judgement noise estimate)

**This is an estimate made by a large language model (LLM) acting as a careful Azerbaijani annotator, NOT human ground truth.** It reads each sentence and asks: does it contain a person, organization or place name (WikiANN conventions: ethnic groups, events, nationalities and common nouns are not entities)?

Sample: 60 wikipedia sentences drawn with `random.Random(0).sample` from the wiki rows of `validation` + `test` (reproduce: `python -m scripts.build_negatives --print-audit-sample 60`). Synthetic hand-written sentences are not audited (written to contain no names).

## Result

- Clear entity (Y): **1 / 60** (#58, a sentence-initial person name) -> **1.7%** noise.
- Borderline (B): **2 / 60** (#28, #29, 'Dünya' = the world, which some annotators tag LOC) -> upper bound **3 / 60 = 5.0%**.
- Everything else N. Noise estimate: **~2% (clear), at most ~5% (with borderline)**; the Wilson 95% interval for 1/60 is about [0.3%, 8.9%], so the <10% bar holds and no filter tightening / rebuild was needed.
- Known failure mode: a capitalised sentence-initial proper noun that also looks like a usual first word (the first-token rule only has corpus statistics to go on). Rate on the NEGATIVE set is therefore a slight over-statement of the false-positive rate if a model tags such a name.

## Judgements

| # | split | id | judgement | sentence | note |
|---|---|---|---|---|---|
| 1 | validation | wiki-15876-3 | N | Burada xalqın taleyi , tarixi proseslərdə rolu , uzaq keçmişi , adət və ənənələri barədə danışılır . |  |
| 2 | test | wiki-20629-11 | N | Yəqin ki , bu kəndin ətrafında çoxlu qındırğa bitkisi varmış . |  |
| 3 | test | wiki-31580-1 | N | Film yanğınsöndürənlərin dəniz və quruda ağır və çətin peşələrindən bəhs edir . |  |
| 4 | validation | wiki-27857-3 | N | Kinoda 1924-cü ildən fəaliyyət göstərir . |  |
| 5 | validation | wiki-55013-9 | N | Burada o küçə uşağı rolunu uğurla oynayırdı . |  |
| 6 | test | wiki-37151-19 | N | Şairin yaradıcılığında vətən mövzusunda əsərlər mühüm yer tutur . |  |
| 7 | test | wiki-17772-5 | N | Yaşayış məntəqəsi adını ərazidəki dağın adından almışdır . |  |
| 8 | test | wiki-17864-8 | N | 2009-cu ilin siyahıyaalınmasına əsasən kəndə 367 nəfər əhali yaşayır . |  |
| 9 | validation | wiki-70621-56 | N | Bankın idarə olunması üzrə bütün səlahiyyətlər , o cümlədən , bank səhmdarlarının ümumi yığıncağının səlahiyyətləri müvəqqəti inzibatçıya keçib . |  |
| 10 | test | wiki-14823-52 | N | Kvars ipində paylaşarkən siqnalıın təbiisönməsi artıq uzun optik trassaları quraşdıranda siqnalın aralıq reqenerasiya problemi üzə çıxır . |  |
| 11 | validation | wiki-5488-1 | N | Universitetlər xaric 5 peşə ali məktəbi var . |  |
| 12 | test | wiki-24764-3 | N | Burada həyat uğrunda mübarizə və insan kədəri məharətlə verilən təsvir vasitələri ilə öz həllini tapmışdır . |  |
| 13 | validation | wiki-2429-105 | N | Bəzi heyvanlar təbiətin sanitarlarıdır . |  |
| 14 | test | wiki-20172-3 | N | Ailəlidir , dörd övladı var . |  |
| 15 | validation | wiki-43014-7 | N | Bu da muğamla rok musiqisinin sintezi əsasında qurulmuşdur . |  |
| 16 | validation | wiki-34173-16 | N | Aktyor yüzə yaxın personaja səhnə ömrü verib . |  |
| 17 | test | wiki-29842-199 | N | Dünyagörüşü dəyişməklə birlikdə əsərləri , gerçəyin həmişə eyni həvəsli və ağrı verən axtarışı içərisindədir . |  |
| 18 | validation | wiki-9159-7 | N | Həmin muğam üçlüyü 20 ilə qədər öz fəaliyyətini davam etdirir . |  |
| 19 | test | wiki-35642-15 | N | Digər layihə simfonik muğamdır . |  |
| 20 | validation | wiki-1116-251 | N | İxracatda ikinci yeri kimya məhsullarının ixracatı tutur . |  |
| 21 | test | wiki-64152-31 | N | Bu sürət səbəbiylə ulduzun ekvatoru olduqca qabarıqdır və yüngülcə yumurtaya bənzər bir sferik quruluşdadır . |  |
| 22 | test | wiki-68062-9 | N | Geniş düzənliyin ortasında yarıuçuq vəziyyətdə yüksələn qüllə bu yerlərdən keçən karvan yolu üstündəki keşikçi qalasının son nişanəsidir . |  |
| 23 | test | wiki-10939-10 | N | Hərbi hospital səhnəsi də məhz orada tarixin yaddaşına köçürülüb . |  |
| 24 | validation | wiki-35194-11 | N | O , tamaşanın təşkili və hazırlanmasında yaxından iştirak edir . |  |
| 25 | validation | wiki-52532-8 | N | O , uzun illərdir ki , dövrü mətbuatda , radio və televiziyada silsilə verilişlərdə muğamlarımızın təbliği ilə məşğul olur . |  |
| 26 | validation | wiki-73337-5 | N | İri dəhliz yerləri aydın görünür . |  |
| 27 | test | wiki-67849-9 | N | Adətən meşəlik , meşə-bozqır və dağ-səhra rayonlarında dəniz səviyyəsindən təxminən 500-600 metrdən 2200 metrə qədər hündürlükdə müşahidə edilir . |  |
| 28 | validation | wiki-67571-3 | B | Dünyanın hər yerində müxtəlif növləri yayılmışdır . | Dünya (the world) is occasionally tagged LOC in WikiANN; here it is a common-noun genitive ("in every part of the world"). |
| 29 | test | wiki-51880-4 | B | Dünyanın çox şəhərlərinin öz gerbi və bayrağı var , lakin çox nadir halda hansısa şəhər öz himninin olması ilə öyünə bilir . | same: Dünyanın = "of the world"; annotator-dependent LOC. |
| 30 | validation | wiki-29430-4 | N | Səsli filmdə neft mövzusu poetik aspektdə öz həllini tapmışdır . |  |
| 31 | test | wiki-39445-55 | N | Daha yüksək morena təxminən 2200 metr yüksəklikdə , aşağı morena isə 1800 metr yüksəklikdə yerləşir . |  |
| 32 | test | wiki-66916-2 | N | Ev-muzeyi ildə 50 mindən artıq insan ziyarət edir . |  |
| 33 | validation | wiki-66030-3 | N | Fəaliyyətə başladığı dövrdə telekanalın prioriteti xəbər yayımı olmuşdur . |  |
| 34 | validation | wiki-61836-3 | N | Əsasən mahnı bəstəçisi və vodevil müğənnisi kimi tanınıb . |  |
| 35 | test | wiki-30055-4 | N | Film üç hekayənin birləşməsi əsasında ekranlaşdırıldığı üçün burada üç ayrı ailənin bədbəxtliklərindən söhbət açılır . |  |
| 36 | validation | wiki-43410-3 | N | Burada boya-başa çatmış , məktəbdə oxumuşdur . |  |
| 37 | test | wiki-57712-21 | N | Romalılar öz ölkələrində vuruşurdu , ona görədə hər dəfə ordu toplaya bilirdi . |  |
| 38 | test | wiki-29484-14 | N | Dəhşətli və işgəncəli istintaq uzun müddət davam edib və aktrisanın güllələnməsi barədə hökm çıxarılıb . |  |
| 39 | validation | wiki-74583-10 | N | 200-dən artıq elmi əsər və 7 monoqrafiya çap etdirmişdir . |  |
| 40 | test | wiki-9149-129 | N | Əvvəllər tarın qolu çanağa birbaşa birləşdirilirdi , yaxud da qol çanağa dəmir vintlərlə bağlanırdı . |  |
| 41 | test | wiki-58064-9 | N | Bu ucuz işçi qüvvəsi daxili bazarda əl əməyinə ehtiyac olan işləri görməli idi . |  |
| 42 | test | wiki-71702-79 | N | Ona 40 min ilmə vurulub . |  |
| 43 | validation | wiki-55013-35 | N | O sistem və kapitalizm əleyhinə bir film kimi pislənir . |  |
| 44 | validation | wiki-67514-18 | N | Digər durnalardan fərqli bataqlıq sahələrdə deyil , ot örtüyü hündür olmayan-çöllərdə , yarımsəhralarda məskunlaşır . |  |
| 45 | test | wiki-43502-13 | N | Eşqdən qəlbimdə bir pünhan mərəz var , ey həkim ! |  |
| 46 | validation | wiki-9222-100 | N | Aysorlar çoxkonfessiyalı olmaqla yanaşı , həm də çox maraqlı adət-ənənələri var . | Aysorlar is an ethnonym (common-noun-like plural); WikiANN does not tag ethnic groups consistently, counted N. |
| 47 | validation | wiki-17761-2 | N | Həmçinin qəsəbədə yay və qış klubları , istirahət parkı , 1941-1945-ci il müharibəsinin iştirakçılarının şərəfinə ucaldılmış abidə və park yerləşir . |  |
| 48 | test | wiki-63647-5 | N | Məhz onlar ilk dəfə olaraq , öz musiqilərində simfonik xordan və qadın vokalından istifadı etmişlər . |  |
| 49 | test | wiki-18051-3 | N | O , heç bir günahı olmayan iki nəfəri qətlə yetirir . |  |
| 50 | test | wiki-13500-23 | N | Eyni zamanda ana olmağa hazırlaşan aktrisanın həyatında baş verən bu qəmgin hadisə onun filmdəki obrazına da təsir etmişdir . |  |
| 51 | test | wiki-50811-36 | N | Nasosu işlətmək üçün benzin mühərrikindən istifadə olunmuşdur . |  |
| 52 | test | wiki-68482-7 | N | Ehtimal nəzəriyyəsi , variasiya hesabının mexanika məsələlərinə tətbiqi və riyazi analizə aid bir sıra işləri nəşr edilmişdir . |  |
| 53 | validation | wiki-70052-10 | N | Bir sıra tədqiqatçılar qarqarların türkdilli olduğunu qeyd edirlər . | qarqarlar = a tribe name, lowercase, N. |
| 54 | test | wiki-1585-41 | N | Maqlar adət-ənənələrinə görə digər təbəqələrdən fərqlənirdilər . | Maqlar = a priestly caste, ethnonym-like, N. |
| 55 | test | wiki-7170-16 | N | Bu illərdə mərkəzdə artıq parçalanmalar başlamışdı . |  |
| 56 | validation | wiki-29430-6 | N | Sonrakı kadrlar neftçilərin istirahətinə , onların bayramına həsr olunmuşdur . |  |
| 57 | validation | wiki-71181-10 | N | Kənd əhalisi azərbaycanlılardan ibarətdir . |  |
| 58 | validation | wiki-50624-14 | Y | Dayvinq , basketbolla maraqlanır , şlyapa kolleksiyası toplayır . | Dayvinq is a person's name (sentence-initial, so the capital-letter filter cannot see it): PER. |
| 59 | test | wiki-68062-7 | N | Qüllənin həm divarları , həm də bürcləri yuxarıya doğru daralıb ensizləşir . |  |
| 60 | validation | wiki-70699-9 | N | O həmçinin rəngkarlıq əsərləri də yaratmış , kitab qrafikası və monumental sənətlə də məşğul olmuşdur . |  |
