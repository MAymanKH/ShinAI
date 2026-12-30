"""Synthetic multilingual recall benchmark for ShinAI embedding models.

Compares google/embeddinggemma-2, Qwen/Qwen3-Embedding-0.6B, and
intfloat/multilingual-e5-large on synthetic group-chat and DM recall workloads
(Egyptian Arabic, Arabizi, code-switching, cross-lingual English<->Arabic, MSA,
English tech, and negative-query distance calibration).

Each model runs in an isolated subprocess so RSS and peak VmHWM memory numbers
are uncontaminated. No measured outputs are written unless ``--output`` is set.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal, cast

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# Synthetic ShinAI corpus (formatted like shin_ai/utils/memory.py)
# ---------------------------------------------------------------------------
CORPUS: list[dict[str, str]] = [
    # --- Hardware / PC builds (Egyptian Arabic + mixed, with hard distractors) ---
    {
        "id": "gpu_4070",
        "text": "User (Ahmed (@ahmed_hw)) said: خلاص جبت الـ 4070 Super أخيراً بعد ما حوشتله سنة كاملة، الأداء في 1440p خرافة\nBot replied: ألف مبروك يا عم، أخيراً هتبطل تشتكي من الفريمات",
    },
    {
        "id": "gpu_5090_joke",
        "text": "User (Omar (@omar_k)) said: لو بعت كليتي ممكن أجيب الـ 5090 ولا لسه هحتاج أبيع الكلية التانية كمان؟\nBot replied: سيب كليتك يا عمر، كارتك القديم شغال وزي الفل",
    },
    {
        "id": "psu_burn",
        "text": "User (Youssef (@joe_eg)) said: الباور سبلاي فرقع إمبارح وطلع ريحة شياط، ربنا ستر إن الماذربورد والبروسيسور ماحصلهمش حاجة\nBot replied: الحمد لله إنها جت في الباور بس، هاتلك حاجة Gold المرة دي",
    },
    {
        "id": "laptop_thinkpad",
        "text": "User (Karim (@karim_dev)) said: اشتريت ThinkPad T14 مستعمل بـ 18 ألف وركبتله 32 جيجا رام، أحسن لابتوب للينكس\nBot replied: اختيار معلمين، الكيبورد بتاعته لوحدها تستاهل",
    },
    {
        "id": "monitor_oled",
        "text": "User (Tarek (@tarek_g)) said: الشاشة الـ OLED خايف منها عشان الـ burn-in خصوصاً إني بسيب الكود مفتوح طول اليوم\nBot replied: لو شغلك كله تيكست وكود الـ IPS لسه أأمن بكتير",
    },
    # --- University / Career / Personal milestones (Egyptian Arabic) ---
    {
        "id": "grad_cairo",
        "text": "User (Ahmed (@ahmed_eng)) said: أخيراً ناقشت مشروع التخرج في هندسة القاهرة وخدنا امتياز يا رجالة!\nBot replied: ألف مبروك يا بشمهندس! تعب الخمس سنين راح في حتة حلوة",
    },
    {
        "id": "new_job_backend",
        "text": "User (Mostafa (@sasa_py)) said: مضيت العقد في شركة فنتك جديدة كـ Backend Engineer وهبدأ يوم الأحد الجاي\nBot replied: مبروك يا مصطفى، العزومة عليك بقى",
    },
    {
        "id": "exam_stress",
        "text": "User (Omar (@omar_k)) said: عندي امتحان داتا ستراكتشر بكرة الصبح ولسه مافتحتش الجرافات، ادعولي أعدي\nBot replied: سيب الموبايل وافتح BFS و DFS دلوقتي، لسه في وقت",
    },
    {
        "id": "freelance_client",
        "text": "User (Nour (@nour_ui)) said: العميل الأجنبي غير رأيه في الديزاين للمرة الرابعة بعد ما كنا خلاص بنسلم المشروع\nBot replied: كلاسيك، لازم يكون في بند تعديلات في العقد الجاي",
    },
    {
        "id": "startup_makhzan",
        "text": "User (Mohamed (@dev_eg)) said: شغال دلوقتي على مشروع مخزن لإدارة المحلات والمخازن، عايزه يبقى خفيف وشغال أوفلاين\nBot replied: فكرة جامدة، الأوفلاين في مصر ميزة أساسية بسبب النت",
    },
    {
        "id": "moving_alex",
        "text": "User (Hossam (@hossam_m)) said: نقلت شغلي إسكندرية الشهر ده، الجو على البحر في الشتا حكاية تانية خالص\nBot replied: يا بختك، ابقى صورلنا الكورنيش في النوة الجاية",
    },
    # --- Food / Everyday Egyptian life ---
    {
        "id": "koshary_spot",
        "text": "User (Seif (@seif_99)) said: جربت كشري أبو طارق تاني إمبارح، الدقة والشطة بتوعه لسه في حتة تانية\nBot replied: جوعتني وأنا ماعنديش معدة أصلاً",
    },
    {
        "id": "coffee_addict",
        "text": "User (Salma (@salma_a)) said: بشرب قهوة تركي سادة الصبح عشان أقدر أفتح عيني، لو ماشربتهاش بصدع طول اليوم\nBot replied: ده إدمان رسمي يا سلمى مش مزاج",
    },
    {
        "id": "power_outage",
        "text": "User (Ziad (@ziad_x)) said: النور قطع عندنا ساعتين والراوتر فصل في نص الميتنج مع التيم\nBot replied: هاتلك mini UPS للراوتر، بيفرق جداً في المواقف دي",
    },
    {
        "id": "sahel_trip",
        "text": "User (Mazen (@mazen_t)) said: طالعين الساحل يوم الخميس الجاي أنا والشباب، حجزنا شاليه في مراسي لمدة تلات أيام\nBot replied: رحلة سعيدة، ماتنساش الصن بلوك عشان ماترجعش طماطم",
    },
    {
        "id": "cat_meshmesh",
        "text": "User (Mariam (@mariam_m)) said: قطي مشمش نام على الكيبورد ومسح نص الملف اللي كنت بكتبه\nBot replied: مشمش بيعمل code review بطريقته الخاصة",
    },
    # --- ShinAI / DevOps / Linux / Code-switching ---
    {
        "id": "chroma_641gb",
        "text": "User (Mohamed (@dev_eg)) said: يا جدعان ملف الـ link_lists.bin في ChromaDB وصل لـ 641 جيجا sparse file وبوظ البوت كله\nBot replied: 641 جيجا عشان ذكرياتكم! لازم ننقله لـ SQLite و Qdrant فوراً",
    },
    {
        "id": "arch_hyprland",
        "text": "User (Mohamed (@dev_eg)) said: حولت اللابتوب لـ Arch Linux مع Hyprland، الـ tiling window manager خلى الشغل أسرع بكتير\nBot replied: خلاص بقيت تقول I use Arch btw في كل جملة",
    },
    {
        "id": "arm64_vps",
        "text": "User (Mohamed (@dev_eg)) said: السيرفر بتاعي Oracle Cloud ARM64 عليه Ubuntu وشغال بـ PM2، الرامات فيه كويسة بس CPU inference محتاج يتظبط\nBot replied: تمام، يبقى نقلل عدد الـ CPU threads عشان مانخنقش البوت",
    },
    {
        "id": "docker_oom",
        "text": "User (Khaled (@khaled_ops)) said: الـ Docker container بتاع الـ worker بيضرب OOM killed كل ما ييجي يعالج ملفات فيديو كبيرة\nBot replied: زود الـ memory limit أو شغل المعالجة في child process تقفل بعد ما تخلص",
    },
    {
        "id": "sqlite_wal",
        "text": "User (Ali (@ali_db)) said: فعلنا WAL mode في SQLite عشان الـ readers مايوقفوش الـ writers، والـ database is locked اختفى تماماً\nBot replied: WAL مع busy_timeout قصير بيحل معظم مشاكل التزامن",
    },
    {
        "id": "whisper_voice",
        "text": "User (Mohamed (@dev_eg)) said: شغلت faster-whisper في process منفصل عشان بعد ما يفرغ الـ voice note يقفل ويرجع الرامات للنظام\nBot replied: خطوة ذكية، كده الرام مش هتفضل محجوزة على الفاضي",
    },
    {
        "id": "pyrogram_flood",
        "text": "User (Hady (@hady_bot)) said: تيليجرام اداني FloodWait 45 ثانية عشان البوت كان بيبعت تعديلات رسالة بسرعة أوي\nBot replied: قلل معدل الـ edit_message واعملي debounce ثانية على الأقل",
    },
    {
        "id": "git_rebase_mess",
        "text": "User (Yasser (@yasser_c)) said: عملت git rebase على main وحصل 15 conflict وندمت إني ماعملتش merge وخلاص\nBot replied: git rebase --abort صديقك الصدوق في اللحظات دي",
    },
    # --- Arabizi / Franco-Arabic ---
    {
        "id": "arabizi_server_down",
        "text": "User (Ramy (@ramy_net)) said: ya shabab el server wa2e3 men nos sa3a w el website msh byfta7 5ales\nBot replied: shof nginx logs awel 7aga, momken el ssl cert 5elset",
    },
    {
        "id": "arabizi_fifa",
        "text": "User (Boda (@boda_fc)) said: min fady nel3ab FIFA el leila? ana gahzt el controller w mesh ha3te2 7ad\nBot replied: kol marra t2ol keda w t5sar 4-0 ya boda",
    },
    {
        "id": "arabizi_gym",
        "text": "User (Fares (@fares_fit)) said: bad2t aro7 el gym 4 ayam fel esboo3 w ba2et banam badry, el far2 fel ta2a mosh tabe3y\nBot replied: 3ash ya fares, kammel matwa2afsh ba3d awel shahr",
    },
    {
        "id": "arabizi_car_repair",
        "text": "User (Sherif (@sherif_m)) said: el 3arabeya bta3ty el battery bt3tha matet fel share3 w estanet el wensh sa3teen\nBot replied: rabena y3awadak, el batareya el gdeeda hatrya7ak seneten",
    },
    {
        "id": "arabizi_bought_gpu",
        "text": "User (Timo (@timo_pc)) said: 5alas eshtreet el keyboard el mechanical b switches brown, sotaha to7fa fel ketaba\nBot replied: mabrook, brown switches a7san balance ben el gaming w el shoghl",
    },
    {
        "id": "arabizi_exam_pass",
        "text": "User (Nadine (@nadine_s)) said: el7amdolellah naga7t f emte7an el IELTS w gebt 7.5 overall!\nBot replied: alf mabrook ya nadine, score gameed gedan",
    },
    # --- Gaming / Movies / Music (Egyptian Arabic + English) ---
    {
        "id": "elden_ring",
        "text": "User (Tarek (@tarek_g)) said: قعدت تلات ساعات عشان أهزم Malenia في Elden Ring، أصعب بوس لعبته في حياتي\nBot replied: بس الإحساس لما وقعت في الآخر ميتوصفش",
    },
    {
        "id": "dune_movie",
        "text": "User (Salma (@salma_a)) said: شفت فيلم Dune Part Two في IMAX، الصوت والتصوير كانوا عالم تاني\nBot replied: ده فعلاً فيلم اتعمل عشان يتشاف على أكبر شاشة ممكنة",
    },
    {
        "id": "valorant_rank",
        "text": "User (Seif (@seif_99)) said: وصلت Diamond في Valorant أخيراً بعد ما كنت محبوس في Platinum تلات سيزونات\nBot replied: عاش، بس استعد للتوكسيك اللي فوق",
    },
    {
        "id": "amr_diab_old",
        "text": "User (Hossam (@hossam_m)) said: أغاني عمرو دياب القديمة بتاعة التسعينات زي تملي معاك ونور العين ماحدش هيعرف يعمل زيها\nBot replied: نوستالجيا جيل كامل فعلاً",
    },
    # --- Modern Standard Arabic (MSA) ---
    {
        "id": "msa_solar",
        "text": "User (Dr_Hassan (@hassan_sci)) said: قرأت تقريراً اليوم عن تطور كفاءة الألواح الشمسية البيروفسكايت وتجاوزها حاجز الثلاثين بالمئة\nBot replied: تقدم واعد جداً في مجال الطاقة المتجددة، خصوصاً إذا تم حل مشكلة عمرها الافتراضي",
    },
    {
        "id": "msa_book_history",
        "text": "User (Laila (@laila_reads)) said: أنصح بشدة بقراءة كتاب مقدمة ابن خلدون لمن يهتم بعلم الاجتماع وفلسفة التاريخ\nBot replied: من أعظم الكتب التأسيسية في التاريخ الإنساني بلا شك",
    },
    {
        "id": "msa_arabic_nlp",
        "text": "User (Walid (@walid_ai)) said: التحدي الأكبر في معالجة اللغة العربية الطبيعية هو تنوع اللهجات الإقليمية وغياب التشكيل في النصوص اليومية\nBot replied: صحيح، والنماذج متعددة اللغات الحديثة بدأت تتجاوز هذه العقبة تدريجياً",
    },
    # --- Pure English (Tech, AI, Personal) ---
    {
        "id": "eng_async_deadlock",
        "text": "User (Sam (@sam_dev)) said: I spent all afternoon debugging an asyncio deadlock caused by calling a blocking SQLite query inside an event loop lock\nBot replied: Wrapping SQLite access in asyncio.to_thread and keeping locks short usually fixes that fast",
    },
    {
        "id": "eng_qdrant_cosine",
        "text": "User (Alex (@alex_ml)) said: Switching our vector store to Qdrant with on-disk HNSW segments cut our container RAM usage by more than half\nBot replied: Nice win, especially when you only query long-term memory on demand",
    },
    {
        "id": "eng_japan_trip",
        "text": "User (Maya (@maya_tr)) said: Just booked flights to Tokyo and Kyoto for cherry blossom season next April, cannot wait to try authentic ramen\nBot replied: Book the shinkansen seats early and pack comfortable walking shoes",
    },
    {
        "id": "eng_rust_rewrite",
        "text": "User (Dan (@dan_rs)) said: Rewrote the log parser from Python to Rust and parsing 5 million lines dropped from 40 seconds to under 1.2 seconds\nBot replied: Classic Rust win for CPU-bound text parsing",
    },
    {
        "id": "eng_postgres_backup",
        "text": "User (Elena (@elena_sre)) said: Reminder that a database replica on the same disk is not a backup; always test restoring your off-site encrypted snapshots\nBot replied: Untested backups are just wishful thinking",
    },
    {
        "id": "eng_allergies_peanuts",
        "text": "User (Leo (@leo_k)) said: Heads up for the team dinner on Friday, I have a severe peanut allergy so Thai food might be tricky\nBot replied: Good catch, let's pick a place with a clear allergen menu",
    },
    {
        "id": "eng_guitar_practice",
        "text": "User (Chris (@chris_m)) said: Finally nailed the barre chord transitions on my acoustic guitar after two months of sore fingertips\nBot replied: Once the F chord clicks, half of all pop songs open up",
    },
    # --- Noisy / Everyday chat filler & hard distractors ---
    {
        "id": "noise_gm_1",
        "text": "User (Ahmed (@ahmed_hw)) said: صباح الخير يا شباب عاملين ايه النهاردة\nBot replied: صباح النور يا أحمد، يومك سعيد",
    },
    {
        "id": "noise_gm_2",
        "text": "User (Omar (@omar_k)) said: السلام عليكم، حد صاحي هنا ولا كله نايم؟\nBot replied: وعليكم السلام، أنا صاحي 24 ساعة",
    },
    {
        "id": "noise_laugh",
        "text": "User (Seif (@seif_99)) said: ههههههههههههه مش قادر بجد فصلت ضحك\nBot replied: تدوم الضحكة يا سيف",
    },
    {
        "id": "noise_ok",
        "text": "User (Karim (@karim_dev)) said: تمام ماشي هشوف الموضوع ده بعدين وأقولك\nBot replied: تمام، خد وقتك",
    },
    {
        "id": "noise_brb",
        "text": "User (Mostafa (@sasa_py)) said: ثواني راجعلكم يا رجالة هعمل شاي وآجي\nBot replied: اعملي كوباية معاك بالنعناع",
    },
    {
        "id": "noise_weather",
        "text": "User (Ziad (@ziad_x)) said: الجو حر موت النهاردة مش طبيعي خالص\nBot replied: اشرب مية كتير واقعد قدام التكييف",
    },
    {
        "id": "noise_bot_ping",
        "text": "User (Mazen (@mazen_t)) said: يا شيناي انت شغال ولا نايم؟\nBot replied: شغال ومركز، اؤمرني",
    },
    {
        "id": "noise_arabizi_hi",
        "text": "User (Ramy (@ramy_net)) said: ezayoko ya ged3an 3amleen eh el naharda?\nBot replied: tamam el7amdolellah, enta a5barak eh?",
    },
    {
        "id": "noise_eng_hi",
        "text": "User (Sam (@sam_dev)) said: hey everyone, happy Friday! any plans for the weekend?\nBot replied: Happy Friday! Probably just catching up on sleep and side projects",
    },
    {
        "id": "noise_thanks",
        "text": "User (Nour (@nour_ui)) said: شكراً جداً يا جماعة تعبتكم معايا النهاردة\nBot replied: العفو يا نور، في أي وقت",
    },
    {
        "id": "distractor_ram",
        "text": "User (Youssef (@joe_eg)) said: أسعار الرامات DDR5 نزلت شوية الشهر ده مقارنة بأول السنة\nBot replied: وقت كويس للتطوير فعلاً",
    },
    {
        "id": "distractor_python_ver",
        "text": "User (Ali (@ali_db)) said: حدثت بايثون لـ 3.13 والـ free-threaded mode شكله مثير للاهتمام للمستقبل\nBot replied: لسه بدري عليه في الإنتاج بس خطوة كبيرة لبايثون",
    },
    {
        "id": "distractor_tea",
        "text": "User (Hossam (@hossam_m)) said: مفيش أحلى من كوباية شاي بلبن مع بقسماط بعد الفجر\nBot replied: فطار مصري أصيل ميه في الميه",
    },
    {
        "id": "distractor_macbook",
        "text": "User (Nour (@nour_ui)) said: بطارية الـ MacBook Air M3 بتقعد معايا اليوم كله من غير شاحن\nBot replied: كفاءة Apple Silicon في البطارية فعلاً مذهلة",
    },
    {
        "id": "distractor_football",
        "text": "User (Boda (@boda_fc)) said: الماتش بتاع الأهلي إمبارح كان فيه توتر لآخر دقيقة في الوقت بدل الضائع\nBot replied: السيناريو المعتاد للدقيقة 90+",
    },
    {
        "id": "distractor_memory_generic",
        "text": "User (Omar (@omar_k)) said: أنا بنسى بسرعة جداً، لازم أكتب كل حاجة في نوتس عشان مأنساش\nBot replied: عشان كده أنا هنا أفكرك بالحاجات المهمة",
    },
]

# ---------------------------------------------------------------------------
# Synthetic retrieval queries across 6 categories + 15 negative queries
# ---------------------------------------------------------------------------
POSITIVE_QUERIES: list[dict[str, object]] = [
    # 1. Egyptian Arabic -> Egyptian Arabic
    {
        "category": "egyptian_ar",
        "query": "مين اشترى كارت شاشة جديد وبيجربه على 1440p",
        "expected": ["gpu_4070"],
    },
    {"category": "egyptian_ar", "query": "مين الباور بتاع جهازه اتحرق وطلع شياط", "expected": ["psu_burn"]},
    {"category": "egyptian_ar", "query": "أحمد عمل إيه في مشروع التخرج بتاعه", "expected": ["grad_cairo"]},
    {"category": "egyptian_ar", "query": "مين لقى شغل جديد في شركة فنتك", "expected": ["new_job_backend"]},
    {
        "category": "egyptian_ar",
        "query": "النت والكهربا اللي فصلوا أثناء الاجتماع",
        "expected": ["power_outage"],
    },
    {
        "category": "egyptian_ar",
        "query": "رحلة الساحل الشمالي وحجز الشاليه في مراسي",
        "expected": ["sahel_trip"],
    },
    {
        "category": "egyptian_ar",
        "query": "اسم قطة مريم اللي بوظت الملف على الكمبيوتر",
        "expected": ["cat_meshmesh"],
    },
    {
        "category": "egyptian_ar",
        "query": "سلمى بتحب تشرب إيه الصبح عشان تصحصح",
        "expected": ["coffee_addict"],
    },
    {
        "category": "egyptian_ar",
        "query": "مين سافر ونقل شغله إسكندرية جنب البحر",
        "expected": ["moving_alex"],
    },
    {"category": "egyptian_ar", "query": "عمر عنده امتحان إيه بكرة وخايف منه", "expected": ["exam_stress"]},
    # 2. Cross-lingual: English query -> Egyptian Arabic / Arabic memory
    {
        "category": "en_to_ar",
        "query": "buying a new graphics card for 1440p gaming",
        "expected": ["gpu_4070"],
    },
    {
        "category": "en_to_ar",
        "query": "engineering graduation project Cairo University",
        "expected": ["grad_cairo"],
    },
    {
        "category": "en_to_ar",
        "query": "offline shop inventory management project Makhzan",
        "expected": ["startup_makhzan"],
    },
    {
        "category": "en_to_ar",
        "query": "best Egyptian koshary restaurant recommendation",
        "expected": ["koshary_spot"],
    },
    {
        "category": "en_to_ar",
        "query": "OLED monitor burn-in risk when coding all day",
        "expected": ["monitor_oled"],
    },
    {
        "category": "en_to_ar",
        "query": "used ThinkPad laptop upgraded RAM for Linux",
        "expected": ["laptop_thinkpad"],
    },
    {"category": "en_to_ar", "query": "cat sleeping on keyboard deleting work", "expected": ["cat_meshmesh"]},
    {
        "category": "en_to_ar",
        "query": "perovskite solar panel efficiency breakthrough",
        "expected": ["msa_solar"],
    },
    {
        "category": "en_to_ar",
        "query": "Ibn Khaldun sociology history book recommendation",
        "expected": ["msa_book_history"],
    },
    {"category": "en_to_ar", "query": "beating Malenia boss fight in Elden Ring", "expected": ["elden_ring"]},
    # 3. Cross-lingual: Arabic query -> English memory
    {
        "category": "ar_to_en",
        "query": "حساسية الفول السوداني قبل عشا الفريق يوم الجمعة",
        "expected": ["eng_allergies_peanuts"],
    },
    {
        "category": "ar_to_en",
        "query": "السفر لليابان طوكيو وكيوتو في موسم الكرز",
        "expected": ["eng_japan_trip"],
    },
    {
        "category": "ar_to_en",
        "query": "مشكلة deadlock في بايثون asyncio مع SQLite",
        "expected": ["eng_async_deadlock"],
    },
    {
        "category": "ar_to_en",
        "query": "إعادة كتابة محلل اللوجات بلغة Rust عشان يبقى أسرع",
        "expected": ["eng_rust_rewrite"],
    },
    {
        "category": "ar_to_en",
        "query": "تعلم العزف على الجيتار وتمرين الـ barre chords",
        "expected": ["eng_guitar_practice"],
    },
    {
        "category": "ar_to_en",
        "query": "النسخ الاحتياطي لقواعد البيانات خارج نفس الهارد",
        "expected": ["eng_postgres_backup"],
    },
    # 4. Arabizi / Franco-Arabic
    {"category": "arabizi", "query": "الموقع والسيرفر وقعوا ومش شغالين", "expected": ["arabizi_server_down"]},
    {"category": "arabizi", "query": "who wants to play FIFA tonight", "expected": ["arabizi_fifa"]},
    {"category": "arabizi", "query": "مين بدأ يروح الجيم أربع أيام في الأسبوع", "expected": ["arabizi_gym"]},
    {
        "category": "arabizi",
        "query": "car battery died in the street waiting for tow truck",
        "expected": ["arabizi_car_repair"],
    },
    {
        "category": "arabizi",
        "query": "mechanical keyboard with brown switches",
        "expected": ["arabizi_bought_gpu"],
    },
    {
        "category": "arabizi",
        "query": "نتيجة امتحان الايلتس نادين جابت كام",
        "expected": ["arabizi_exam_pass"],
    },
    {"category": "arabizi", "query": "meen gab kart shasha gdeed 4070", "expected": ["gpu_4070"]},
    {
        "category": "arabizi",
        "query": "el database beta3et chroma ba2et 641 giga",
        "expected": ["chroma_641gb"],
    },
    # 5. Code-switching & DevOps / Tech
    {
        "category": "code_switch",
        "query": "مشكلة ملف ChromaDB اللي مساحته 641 جيجا",
        "expected": ["chroma_641gb"],
    },
    {
        "category": "code_switch",
        "query": "تثبيت Arch Linux مع Hyprland على اللابتوب",
        "expected": ["arch_hyprland"],
    },
    {
        "category": "code_switch",
        "query": "تشغيل البوت على سيرفر Oracle ARM64 بـ PM2",
        "expected": ["arm64_vps"],
    },
    {
        "category": "code_switch",
        "query": "الـ container بتاع Docker بيضرب OOM مع الفيديوهات",
        "expected": ["docker_oom"],
    },
    {
        "category": "code_switch",
        "query": "حل مشكلة database is locked في SQLite بـ WAL",
        "expected": ["sqlite_wal"],
    },
    {
        "category": "code_switch",
        "query": "عزل faster-whisper في process منفصل لتوفير الرام",
        "expected": ["whisper_voice"],
    },
    {
        "category": "code_switch",
        "query": "تيليجرام FloodWait بسبب تعديل الرسائل بسرعة",
        "expected": ["pyrogram_flood"],
    },
    {
        "category": "code_switch",
        "query": "تعارضات git rebase على برانش main",
        "expected": ["git_rebase_mess"],
    },
    # 6. Pure English -> English / Tech
    {
        "category": "english",
        "query": "reducing Qdrant RAM with on-disk HNSW vectors",
        "expected": ["eng_qdrant_cosine"],
    },
    {
        "category": "english",
        "query": "asyncio event loop hang caused by blocking database lock",
        "expected": ["eng_async_deadlock"],
    },
    {
        "category": "english",
        "query": "why same-disk replication does not replace off-site backups",
        "expected": ["eng_postgres_backup"],
    },
    {
        "category": "english",
        "query": "speeding up log file parsing from Python to Rust",
        "expected": ["eng_rust_rewrite"],
    },
    {
        "category": "english",
        "query": "team dinner food allergy warning",
        "expected": ["eng_allergies_peanuts"],
    },
    {"category": "english", "query": "seeing Dune 2 in IMAX theater", "expected": ["dune_movie"]},
]

# Queries whose topics do not exist anywhere in CORPUS (for calibrating lookup_max_distance)
NEGATIVE_QUERIES: list[str] = [
    "وصفة عمل الملوخية بالأرانب على الطريقة المصرية",
    "نتائج انتخابات البرلمان الأوروبي الأخيرة",
    "كيف أستخرج رخصة قيادة دولية من المرور",
    "موعد خسوف القمر القادم في القاهرة",
    "أفضل شركة تأمين طبي للعائلات في دبي",
    "سعر جرام الذهب عيار 21 النهاردة",
    "تذاكر حفلة الأوبرا المصرية الأسبوع الجاي",
    "how to configure Kubernetes Istio service mesh mTLS",
    "best sourdough bread fermentation temperature and hydration",
    "Formula 1 Monaco Grand Prix qualifying lap record",
    "symptoms of vitamin D deficiency and dosage recommendations",
    "mortgage interest rate trends in Canada 2026",
    "ezay a3mel passport gdeed fel 3abasya",
    "el match bta3 el basketball NBA finals",
    "زراعة النعناع والريحان في البلكونة في الصيف",
]

DtypeName = Literal["float32", "bfloat16", "auto"]

MODELS: list[tuple[str, DtypeName]] = [
    ("google/embeddinggemma-2", "bfloat16"),
    ("google/embeddinggemma-2", "float32"),
    ("Qwen/Qwen3-Embedding-0.6B", "float32"),
    ("intfloat/multilingual-e5-large", "float32"),
]


def _parse_model_specs(specs: list[str] | None) -> list[tuple[str, DtypeName]]:
    if not specs:
        return list(MODELS)
    parsed: list[tuple[str, DtypeName]] = []
    for raw in specs:
        if ":" in raw:
            model_name, dtype_str = raw.rsplit(":", 1)
        else:
            model_name, dtype_str = raw, "float32"
        model_name = model_name.strip()
        dtype_norm = dtype_str.strip().lower()
        if not model_name:
            raise ValueError(f"Invalid model spec: {raw!r}")
        if dtype_norm not in ("float32", "bfloat16", "auto"):
            raise ValueError(f"Unsupported dtype {dtype_norm!r} in {raw!r}")
        parsed.append((model_name, cast(DtypeName, dtype_norm)))
    return parsed


def _read_proc_mem_mib() -> tuple[float, float]:
    """Return (VmRSS MiB, VmHWM peak MiB) from /proc/self/status."""
    rss_kb = hwm_kb = 0.0
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return 0.0, 0.0
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            rss_kb = float(line.split()[1])
        elif line.startswith("VmHWM:"):
            hwm_kb = float(line.split()[1])
    return round(rss_kb / 1024.0, 1), round(hwm_kb / 1024.0, 1)


def _compute_metrics(
    doc_vecs: np.ndarray,
    pos_q_vecs: np.ndarray,
    neg_q_vecs: np.ndarray,
    doc_ids: list[str],
    default_gate: float,
) -> dict:
    # Normalize defensively (Matryoshka slices need renormalization)
    doc_vecs = doc_vecs / np.clip(np.linalg.norm(doc_vecs, axis=1, keepdims=True), 1e-12, None)
    pos_q_vecs = pos_q_vecs / np.clip(np.linalg.norm(pos_q_vecs, axis=1, keepdims=True), 1e-12, None)
    neg_q_vecs = neg_q_vecs / np.clip(np.linalg.norm(neg_q_vecs, axis=1, keepdims=True), 1e-12, None)

    pos_sims = pos_q_vecs @ doc_vecs.T  # (n_pos, n_docs)
    neg_sims = neg_q_vecs @ doc_vecs.T  # (n_neg, n_docs)

    r1 = r3 = r5 = 0
    mrr_sum = 0.0
    by_cat: dict[str, dict[str, list[float]]] = {}
    pos_top1_scores: list[float] = []
    pos_expected_scores: list[float] = []
    misses: list[dict] = []

    for i, item in enumerate(POSITIVE_QUERIES):
        cat = str(item["category"])
        expected = set(item["expected"])  # type: ignore[arg-type]
        scores = pos_sims[i]
        order = np.argsort(-scores)
        ranked_ids = [doc_ids[idx] for idx in order]

        rank = next((r + 1 for r, did in enumerate(ranked_ids[:10]) if did in expected), None)
        hit1 = 1.0 if (rank is not None and rank == 1) else 0.0
        hit3 = 1.0 if (rank is not None and rank <= 3) else 0.0
        hit5 = 1.0 if (rank is not None and rank <= 5) else 0.0
        rr = (1.0 / rank) if rank is not None else 0.0

        r1 += int(hit1)
        r3 += int(hit3)
        r5 += int(hit5)
        mrr_sum += rr

        bucket = by_cat.setdefault(cat, {"r1": [], "r3": [], "mrr": []})
        bucket["r1"].append(hit1)
        bucket["r3"].append(hit3)
        bucket["mrr"].append(rr)

        best_exp_score = max(float(scores[doc_ids.index(eid)]) for eid in expected)
        pos_expected_scores.append(best_exp_score)
        pos_top1_scores.append(float(scores[order[0]]))

        if not hit1:
            misses.append(
                {
                    "category": cat,
                    "query": item["query"],
                    "expected": sorted(expected),
                    "expected_score": round(best_exp_score, 4),
                    "got_top1": ranked_ids[0],
                    "got_top1_score": round(float(scores[order[0]]), 4),
                    "rank": rank,
                }
            )

    neg_top1_scores = [float(np.max(neg_sims[i])) for i in range(len(NEGATIVE_QUERIES))]

    # ROC-AUC of positive expected score vs negative max score
    auc_hits = 0.0
    total_pairs = len(pos_expected_scores) * len(neg_top1_scores)
    for p in pos_expected_scores:
        for n in neg_top1_scores:
            if p > n:
                auc_hits += 1.0
            elif p == n:
                auc_hits += 0.5
    roc_auc = auc_hits / total_pairs

    # Sweep cosine distance threshold to find best F1 (pos admitted vs neg rejected)
    best_f1 = -1.0
    best_stats: dict[str, float] = {}
    for step in range(5, 95):
        gate = round(step / 100.0, 2)
        min_sim = 1.0 - gate
        tp = sum(s >= min_sim for s in pos_expected_scores)
        fn = len(pos_expected_scores) - tp
        fp = sum(s >= min_sim for s in neg_top1_scores)
        tn = len(neg_top1_scores) - fp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_stats = {
                "gate": gate,
                "f1": round(f1, 4),
                "pos_recall": round(rec, 4),
                "neg_reject_rate": round(tn / len(neg_top1_scores), 4),
            }

    # Stats at ShinAI's configured default gate
    def_min_sim = 1.0 - default_gate
    def_pos_rec = sum(s >= def_min_sim for s in pos_expected_scores) / len(pos_expected_scores)
    def_neg_rej = sum(s < def_min_sim for s in neg_top1_scores) / len(neg_top1_scores)

    n = len(POSITIVE_QUERIES)
    return {
        "dim": int(doc_vecs.shape[1]),
        "recall_at_1": round(r1 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "mrr_at_10": round(mrr_sum / n, 4),
        "by_category": {
            cat: {
                "n": len(vals["r1"]),
                "r1": round(sum(vals["r1"]) / len(vals["r1"]), 4),
                "r3": round(sum(vals["r3"]) / len(vals["r3"]), 4),
                "mrr": round(sum(vals["mrr"]) / len(vals["mrr"]), 4),
            }
            for cat, vals in by_cat.items()
        },
        "scores": {
            "pos_median": round(float(np.median(pos_expected_scores)), 4),
            "pos_p10": round(float(np.percentile(pos_expected_scores, 10)), 4),
            "neg_median": round(float(np.median(neg_top1_scores)), 4),
            "neg_p90": round(float(np.percentile(neg_top1_scores, 90)), 4),
            "margin_med_pos_vs_p90_neg": round(
                float(np.median(pos_expected_scores) - np.percentile(neg_top1_scores, 90)), 4
            ),
            "roc_auc": round(roc_auc, 4),
        },
        "default_gate_eval": {
            "gate": default_gate,
            "pos_recall": round(def_pos_rec, 4),
            "neg_reject_rate": round(def_neg_rej, 4),
        },
        "optimal_gate": best_stats,
        "misses_at_1": misses,
    }


async def _run_single_model(
    model_name: str,
    dtype_name: DtypeName = "float32",
    *,
    cpu_threads: int = 2,
    batch_size: int = 16,
    truncate_dim: int | None = None,
) -> dict:
    from shin_ai.services.embeddings import EmbeddingService
    from shin_ai.settings import EmbeddingSettings, default_lookup_max_distance

    baseline_rss, _ = _read_proc_mem_mib()
    service = EmbeddingService(
        EmbeddingSettings(
            model=model_name,
            max_concurrency=1,
            batch_size=batch_size,
            cpu_threads=cpu_threads,
            dtype=dtype_name,
            text_only=True,
            truncate_dim=truncate_dim,
        )
    )

    t0 = time.perf_counter()
    model = await asyncio.to_thread(service._get_model)
    load_s = time.perf_counter() - t0
    after_load_rss, _ = _read_proc_mem_mib()

    # Warmup (1 query + 1 doc) so first-call allocator overhead does not skew latency.
    _ = await service.encode_query("warmup query")
    _ = await service.encode_document("warmup document")

    # Encode corpus documents in batches like memory_index.py.
    doc_texts = [item["text"] for item in CORPUS]
    doc_ids = [item["id"] for item in CORPUS]
    t_doc = time.perf_counter()
    doc_vecs = np.asarray(await service.encode_document(doc_texts), dtype=np.float32)
    doc_elapsed_s = time.perf_counter() - t_doc
    docs_per_sec = len(doc_texts) / doc_elapsed_s

    # Encode positive queries one-by-one (interactive latency).
    query_latencies_ms: list[float] = []
    pos_vecs_list = []
    for item in POSITIVE_QUERIES:
        tq = time.perf_counter()
        vec = await service.encode_query(str(item["query"]))
        query_latencies_ms.append((time.perf_counter() - tq) * 1000.0)
        pos_vecs_list.append(np.asarray(vec, dtype=np.float32))
    pos_q_vecs = np.stack(pos_vecs_list, axis=0)

    # Encode negative queries.
    neg_vecs_list = []
    for query in NEGATIVE_QUERIES:
        tq = time.perf_counter()
        vec = await service.encode_query(query)
        query_latencies_ms.append((time.perf_counter() - tq) * 1000.0)
        neg_vecs_list.append(np.asarray(vec, dtype=np.float32))
    neg_q_vecs = np.stack(neg_vecs_list, axis=0)

    steady_rss, peak_hwm = _read_proc_mem_mib()

    prompts_present = dict(getattr(model, "prompts", {}) or {})
    param_count = sum(p.numel() for p in model.parameters())
    actual_dtype = str(next(model.parameters()).dtype)

    default_gate = default_lookup_max_distance(model_name)
    full_metrics = _compute_metrics(doc_vecs, pos_q_vecs, neg_q_vecs, doc_ids, default_gate)

    # Matryoshka slice checks for models that support MRL (EmbeddingGemma 2, Qwen3-Embedding).
    mrl_results = {}
    if "embeddinggemma" in model_name.lower() or "qwen3-embedding" in model_name.lower():
        for dim in (512, 256):
            if dim < doc_vecs.shape[1]:
                m = _compute_metrics(
                    doc_vecs[:, :dim], pos_q_vecs[:, :dim], neg_q_vecs[:, :dim], doc_ids, default_gate
                )
                mrl_results[str(dim)] = {
                    "r1": m["recall_at_1"],
                    "r3": m["recall_at_3"],
                    "mrr": m["mrr_at_10"],
                    "roc_auc": m["scores"]["roc_auc"],
                    "storage_333k_mib": round(333_414 * dim * 4 / (1024 * 1024), 1),
                }

    await service.close()

    dim = int(doc_vecs.shape[1])
    return {
        "model": model_name,
        "dtype": actual_dtype,
        "label": f"{model_name} ({dtype_name})",
        "params_m": round(param_count / 1e6, 1),
        "dim": dim,
        "storage_333k_mib": round(333_414 * dim * 4 / (1024 * 1024), 1),
        "prompts_keys": sorted(prompts_present.keys()),
        "load_seconds": round(load_s, 2),
        "rss_baseline_mib": baseline_rss,
        "rss_after_load_mib": after_load_rss,
        "rss_steady_mib": steady_rss,
        "rss_peak_mib": peak_hwm,
        "query_latency_ms": {
            "median": round(statistics.median(query_latencies_ms), 1),
            "p95": round(float(np.percentile(query_latencies_ms, 95)), 1),
            "mean": round(statistics.mean(query_latencies_ms), 1),
        },
        "doc_throughput_per_sec": round(docs_per_sec, 2),
        "est_333k_reembed_hours_local_2threads": round(333_414 / docs_per_sec / 3600.0, 2),
        "metrics": full_metrics,
        "matryoshka": mrl_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model specs as MODEL or MODEL:DTYPE (default: Gemma 2 bf16/fp32, Qwen3-0.6B, E5-large)",
    )
    parser.add_argument("--cpu-threads", type=int, default=2, help="PyTorch CPU threads per worker")
    parser.add_argument("--batch-size", type=int, default=16, help="Document encoding batch size")
    parser.add_argument("--truncate-dim", type=int, default=None, help="Optional Matryoshka truncate_dim")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full JSON results (keep measured outputs outside Git)",
    )
    parser.add_argument("--worker", nargs=2, metavar=("MODEL", "DTYPE"), help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.worker is not None:
        model_name, dtype_name = args.worker
        result = asyncio.run(
            _run_single_model(
                model_name,
                cast(DtypeName, dtype_name),
                cpu_threads=args.cpu_threads,
                batch_size=args.batch_size,
                truncate_dim=args.truncate_dim,
            )
        )
        print("RESULT_JSON:" + json.dumps(result, ensure_ascii=False))
        return

    model_specs = _parse_model_specs(args.models)
    all_results = []
    for model_name, dtype_name in model_specs:
        print(
            f"\n>>> Benchmarking {model_name} [{dtype_name}] (isolated subprocess, cpu_threads={args.cpu_threads})...",
            flush=True,
        )
        env = os.environ.copy()
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            model_name,
            dtype_name,
            "--cpu-threads",
            str(args.cpu_threads),
            "--batch-size",
            str(args.batch_size),
        ]
        if args.truncate_dim is not None:
            cmd.extend(["--truncate-dim", str(args.truncate_dim)])
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            print(
                f"FAILED for {model_name} [{dtype_name}]:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                file=sys.stderr,
            )
            sys.exit(proc.returncode)
        line = next(line for line in reversed(proc.stdout.splitlines()) if line.startswith("RESULT_JSON:"))
        data = json.loads(line[len("RESULT_JSON:") :])
        all_results.append(data)
        m = data["metrics"]
        print(
            f"    DONE: params={data['params_m']}M dtype={data['dtype']} dim={data['dim']} "
            f"R@1={m['recall_at_1'] * 100:.1f}% R@3={m['recall_at_3'] * 100:.1f}% MRR={m['mrr_at_10'] * 100:.1f}% "
            f"AUC={m['scores']['roc_auc']:.3f} q_med={data['query_latency_ms']['median']}ms "
            f"docs/s={data['doc_throughput_per_sec']} peak_RSS={data['rss_peak_mib']}MiB",
            flush=True,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved full results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
