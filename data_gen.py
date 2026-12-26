"""
Sinh corpus tiếng Việt tổng hợp cho mô hình Decoder-only (không LaTeX).

Mỗi dòng là một câu hoàn chỉnh hoặc một hội thoại "A: ... B: ...".

Cách chạy:
    python data_gen.py                      # 700.000 dòng, ghi vào CORPUS_PATH
    python data_gen.py -n 1000000           # đổi số dòng
    python data_gen.py -n 20000 -o thu.txt  # chạy thử nhỏ

Đặc điểm:
    - Chỉ dùng thư viện chuẩn, sinh song song theo từng lô (batch).
    - Cùng seed thì ra cùng kết quả, không phụ thuộc số tiến trình.
    - Không trùng dòng; xáo trộn trên đĩa nên tốn ít RAM.
    - Lỗi chính tả / teencode chỉ nằm ở lượt người hỏi (A), lượt trả lời (B)
      luôn viết chuẩn, để mô hình hiểu được chữ sai mà không bắt chước.
"""

import argparse
import hashlib
import multiprocessing as mp
import os
import random
import re
import shutil
import tempfile
import time
import unicodedata
from collections import Counter

# Lấy đường dẫn từ config.py; nếu không có thì dùng mặc định để vẫn chạy được
try:
    from config import CORPUS_PATH
except ImportError:
    CORPUS_PATH = os.path.join("data", "corpus.txt")

DEFAULT_NUM_SAMPLES = 1_000_000
CHUNK_SIZE = 5_000      # số mẫu mỗi lô
NUM_BUCKETS = 32        # số file tạm dùng để xáo trộn
CHUNKS_PER_ROUND = 8    # số lô mỗi đợt, cố định để kết quả không đổi theo số CPU

R = random.Random(42)   # bộ sinh ngẫu nhiên riêng, không đụng tới random toàn cục


# =====================================================================
# 1. TIỆN ÍCH
# =====================================================================

def pick(seq):
    return R.choice(seq)


def split(text):
    """Tách chuỗi 'a|b|c' thành danh sách."""
    return text.split("|")


_SENT_START = re.compile(r"(^|[.!?]\s+|[.!?]\s+“|^“)(\w)")


def cap(text):
    """Chuẩn hóa khoảng trắng và viết hoa đầu mỗi câu."""
    text = " ".join(text.split())
    return _SENT_START.sub(lambda m: m.group(1) + m.group(2).upper(), text)


def upfirst(text):
    return text[:1].upper() + text[1:]


DIGITS = split("không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín")


def so_chu(n):
    """Đọc số nguyên 0..999999 bằng chữ tiếng Việt."""
    if n < 10:
        return DIGITS[n]
    if n < 100:
        chuc, dv = divmod(n, 10)
        head = "mười" if chuc == 1 else f"{DIGITS[chuc]} mươi"
        if dv == 0:
            return head
        if dv == 5:
            tail = "lăm"
        elif dv == 1 and chuc > 1:
            tail = "mốt"
        elif dv == 4 and chuc > 1:
            tail = pick(["bốn", "tư"])
        else:
            tail = DIGITS[dv]
        return f"{head} {tail}"
    if n < 1000:
        tram, du = divmod(n, 100)
        head = f"{DIGITS[tram]} trăm"
        if du == 0:
            return head
        if du < 10:
            return f"{head} linh {DIGITS[du]}"
        return f"{head} {so_chu(du)}"
    nghin, du = divmod(n, 1000)
    head = f"{so_chu(nghin)} nghìn"
    if du == 0:
        return head
    if du < 100:
        prefix = "không trăm linh" if du < 10 else "không trăm"
        return f"{head} {prefix} {so_chu(du)}"
    return f"{head} {so_chu(du)}"


def tien(k):
    """k là số nghìn đồng."""
    if k >= 1000:
        trieu, du = divmod(k, 1000)
        return f"{trieu} triệu {du} nghìn đồng" if du else f"{trieu} triệu đồng"
    return pick([f"{k} nghìn đồng", f"{k} nghìn", f"{so_chu(k)} nghìn đồng"])


def bo_dau(text):
    """Bỏ toàn bộ dấu tiếng Việt."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


TEENCODE = {
    "không": ["ko", "k", "hông", "hong", "khum"], "được": ["đc", "dc"],
    "gì": ["j", "gì"], "rồi": ["r", "rùi", "òi"], "biết": ["bít", "bik"],
    "với": ["vs", "zới"], "vậy": ["z", "zậy"], "đi": ["ik", "đi"],
    "thôi": ["thui"], "yêu": ["iu"], "hôm": ["hum"], "quá": ["wá", "quớ"],
    "luôn": ["lun"], "bây giờ": ["bh", "bi giờ"], "muốn": ["mún"],
    "nhiều": ["nhìu"], "bạn": ["b", "bn"], "mình": ["mk", "mik"],
    "cũng": ["cx"], "bình thường": ["bt"], "trời ơi": ["tr ơi"],
}
_TEEN_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, TEENCODE), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def viet_teen(text):
    text = _TEEN_RE.sub(
        lambda m: pick(TEENCODE[m.group(1).lower()]) if R.random() < 0.85 else m.group(1),
        text,
    )
    if R.random() < 0.35:
        text = text.rstrip(".?!") + pick([" á", " nè", " hihi", " hic", " :))", " =))"])
    return text.lower() if R.random() < 0.6 else text


def viet_sai(text):
    """Mô phỏng lỗi gõ phổ biến: thiếu dấu, viết dính, viết thường."""
    kieu = R.randrange(4)
    if kieu == 0:                      # mất hết dấu
        return bo_dau(text).lower()
    words = text.split()
    if kieu == 1:                      # thiếu dấu vài chữ
        words = [bo_dau(w) if R.random() < 0.4 else w for w in words]
        return " ".join(words).lower()
    if kieu == 2 and len(words) > 2:   # viết dính 1-2 chỗ
        for _ in range(R.randint(1, 2)):
            if len(words) > 2:
                i = R.randrange(len(words) - 1)
                words[i:i + 2] = [words[i] + words[i + 1]]
        return " ".join(words)
    return text.lower().rstrip("?.!")  # không viết hoa, không dấu câu


def hoi_thoai(*turns, noise=None):
    """Ghép các lượt nói thành một dòng. noise chỉ áp dụng cho lượt của A."""
    out = []
    for i, t in enumerate(turns):
        t = cap(t)
        if noise and i % 2 == 0:
            t = noise(t)
        out.append(f"{'AB'[i % 2]}: {t}")
    return " ".join(out)


# =====================================================================
# 2. XƯNG HÔ
#    (A tự xưng, A gọi B, B tự xưng, B gọi A, A lễ phép, B lễ phép)
# =====================================================================

BAN_BE = [
    ("mình", "bạn", "mình", "bạn", False, False),
    ("tớ", "cậu", "tớ", "cậu", False, False),
    ("em", "anh", "anh", "em", True, False),
    ("em", "chị", "chị", "em", True, False),
    ("anh", "em", "em", "anh", False, True),
    ("chị", "em", "em", "chị", False, True),
]
NGUOI_LON = [
    ("cháu", "bác", "bác", "cháu", True, False),
    ("cháu", "cô", "cô", "cháu", True, False),
    ("cháu", "chú", "chú", "cháu", True, False),
]
GIA_DINH = [
    ("mẹ", "con", "con", "mẹ", False, True),
    ("bố", "con", "con", "bố", False, True),
    ("bà", "cháu", "cháu", "bà", False, True),
    ("ông", "cháu", "cháu", "ông", False, True),
]


def xh(nhom=BAN_BE):
    a, b, c, d, pa, pb = pick(nhom)
    return {"a": a, "b": b, "c": c, "d": d, "pa": pa, "pb": pb}


def le_phep(text, polite):
    """Thêm 'ạ' cho người vai dưới."""
    if not polite or R.random() < 0.35:
        return text
    m = re.match(r"^(.*?)([.?!]*)$", text)
    body, end = m.group(1), m.group(2)
    if body.endswith((" nhỉ", " à", " ạ", " nha", " nhé")):
        return text
    return f"{body} ạ{end}"


def da(text, polite):
    if polite and R.random() < 0.5:
        return "Dạ, " + text
    return text


# =====================================================================
# 3. TỪ VỰNG
# =====================================================================

MALE_NAMES = split(
    "Bảo|Bình|Cường|Dũng|Duy|Đạt|Đức|Hải|Hiếu|Hoàng|Hùng|Huy|Khang|Khoa|Kiên|Long|Nam|"
    "Phong|Phúc|Quân|Quang|Sơn|Thắng|Thành|Thịnh|Tiến|Trung|Tuấn|Tùng|Việt"
)
FEMALE_NAMES = split(
    "Chi|Hà|Hạnh|Hân|Hoa|Hương|Lan|Linh|Mai|My|Nga|Ngân|Ngọc|Nhi|Nhung|Phương|Quỳnh|"
    "Thảo|Thu|Thủy|Trang|Trinh|Uyên|Vân|Vy|Yến"
)
NAMES = MALE_NAMES + FEMALE_NAMES


def ten(pronoun):
    """Chọn tên hợp với đại từ xưng hô."""
    if pronoun in ("anh", "chú", "bố", "ông", "thầy"):
        return pick(MALE_NAMES)
    if pronoun in ("chị", "cô", "mẹ", "bà"):
        return pick(FEMALE_NAMES)
    return pick(NAMES)


CITIES = split(
    "Hà Nội|Thành phố Hồ Chí Minh|Đà Nẵng|Hải Phòng|Cần Thơ|Huế|Đà Lạt|Nha Trang|Vinh|"
    "Quy Nhơn|Buôn Ma Thuột|Vũng Tàu|Hạ Long|Thanh Hóa|Nam Định|Phan Thiết|Long Xuyên|"
    "Sa Pa|Hội An|Pleiku|Cà Mau|Rạch Giá|Thái Nguyên|Việt Trì|Đồng Hới"
)
# (nghề, nơi làm, công việc)
JOBS = [
    ("giáo viên", "một trường cấp hai", "soạn giáo án"),
    ("bác sĩ", "bệnh viện thành phố", "khám cho bệnh nhân"),
    ("y tá", "một phòng khám", "chăm sóc bệnh nhân"),
    ("lập trình viên", "một công ty phần mềm", "sửa lỗi chương trình"),
    ("kế toán", "một công ty xây dựng", "kiểm tra sổ sách"),
    ("kỹ sư", "một nhà máy điện tử", "kiểm tra dây chuyền"),
    ("đầu bếp", "một nhà hàng", "chuẩn bị món ăn"),
    ("thợ may", "một tiệm may nhỏ", "may quần áo cho khách"),
    ("nông dân", "trang trại của gia đình", "chăm sóc vườn rau"),
    ("nhân viên bán hàng", "một siêu thị", "sắp xếp hàng hóa"),
    ("hướng dẫn viên du lịch", "một công ty lữ hành", "dẫn khách tham quan"),
    ("nhà thiết kế đồ họa", "một công ty quảng cáo", "vẽ áp phích"),
    ("sinh viên", "trường đại học", "ôn thi"),
    ("thợ sửa xe", "một tiệm ở đầu ngõ", "sửa xe máy"),
    ("phóng viên", "một tòa soạn", "viết bài"),
    ("dược sĩ", "một hiệu thuốc", "tư vấn cho khách"),
]
HOBBIES = split(
    "đọc sách|nghe nhạc|trồng cây|nấu ăn|đá bóng|đi bơi|vẽ tranh|chụp ảnh|chạy bộ|đạp xe|"
    "chơi cờ|đan len|câu cá|làm bánh|xem phim|chơi đàn ghi ta|học ngoại ngữ|đi du lịch|"
    "chơi cầu lông|viết nhật ký|gấp giấy|chăm mèo|tập yoga|leo núi|hát karaoke"
)
FEEL_HOBBY = split(
    "thấy đầu óc nhẹ nhõm hơn|quên hết mệt mỏi|có thêm năng lượng|thấy rất thư giãn|"
    "gặp được nhiều bạn mới|học được nhiều điều hay|ngủ ngon hơn|thấy vui cả ngày"
)
FREQ = split("mỗi tối|mỗi sáng|vào cuối tuần|hai lần một tuần|khi rảnh rỗi|sau giờ làm|vào chủ nhật")
FUTURE = split("tối nay|chiều nay|sáng mai|tối mai|cuối tuần này|chủ nhật này|thứ bảy tới|tuần sau")
PAST = split("hôm qua|tối qua|cuối tuần trước|hôm chủ nhật|sáng nay|hôm thứ bảy")
OUTINGS = split(
    "đi xem phim|đi uống cà phê|đi dạo công viên|đi nhà sách|đi ăn kem|đi đá bóng|đi bơi|"
    "đi chợ đêm|đi thăm bảo tàng|đi đạp xe|đi ăn lẩu|đi ăn chè|đi chơi cầu lông|đi nghe nhạc"
)

def gio_hen(t):
    """Giờ hẹn hợp với buổi trong ngày."""
    if "tối" in t:
        return f"{R.randint(6, 8)} giờ tối"
    if "chiều" in t:
        return f"{R.randint(2, 5)} giờ chiều"
    return f"{R.randint(7, 10)} giờ sáng"


# Thời tiết: mô tả -> lời khuyên phù hợp
WEATHER = [
    ("nắng gắt", "nhớ đội mũ và uống nhiều nước"),
    ("nóng oi bức", "nên tránh ra ngoài lúc giữa trưa"),
    ("mưa to", "ra đường nhớ mang áo mưa"),
    ("mưa phùn", "đi xe nhớ chạy chậm kẻo trơn"),
    ("se se lạnh", "nên mặc thêm áo khoác mỏng"),
    ("rét đậm", "nhớ mặc ấm và quàng khăn"),
    ("mát mẻ", "rất hợp để đi dạo"),
    ("trong xanh và có gió nhẹ", "đi chơi ngoài trời thì tuyệt lắm"),
    ("nhiều mây, có thể sắp mưa", "nên mang theo ô cho chắc"),
    ("có sương mù dày", "đi đường nhớ bật đèn xe"),
    ("gió rất mạnh", "hạn chế đứng dưới cây to"),
]

FOODS = split(
    "phở bò|phở gà|bún chả|bún bò Huế|cơm tấm|bánh mì trứng|xôi gà|miến lươn|mì Quảng|"
    "hủ tiếu|bánh cuốn|bún riêu|cháo sườn|cơm rang|bánh xèo|bún đậu mắm tôm|cao lầu|nem rán"
)
HOME_FOODS = split(
    "canh chua cá|thịt kho trứng|rau muống xào tỏi|đậu phụ sốt cà chua|cá kho tộ|"
    "canh bí đỏ|gà luộc|sườn xào chua ngọt|trứng chiên|canh rau ngót|tôm rang|bò xào cần tây"
)
FOOD_PRAISE = split(
    "ngon tuyệt|rất đậm đà|thơm phức|vừa miệng lắm|hơi mặn một chút|hơi cay nhưng ngon|"
    "nóng hổi và thơm|ngon hơn mọi khi"
)
DRINKS = split(
    "trà đá|cà phê sữa đá|cà phê đen|trà sữa|nước cam|nước mía|sinh tố bơ|sinh tố xoài|"
    "nước dừa|trà chanh|sữa đậu nành|nước chanh"
)

# =====================================================================
# 4. CHÀO HỎI, GIỚI THIỆU
# =====================================================================

def g_chao_hoi():
    k = R.randrange(5)
    if k == 0:
        x = xh(BAN_BE + NGUOI_LON)
        hello = pick([f"chào {x['b']}", f"xin chào {x['b']}", f"{x['a']} chào {x['b']}", f"{x['b']} ơi"])
        q = pick([f"dạo này {x['b']} thế nào?", f"lâu rồi không gặp, {x['b']} khỏe không?",
                  f"hôm nay {x['b']} thấy trong người ra sao?", f"công việc của {x['b']} dạo này ổn chứ?"])
        state, react = pick([
            ("khỏe lắm", "nghe vậy là vui rồi"), ("vẫn bình thường", "bình yên là tốt rồi"),
            ("hơi bận một chút", "bận thì cũng nhớ nghỉ ngơi nhé"),
            ("hơi mệt vì thiếu ngủ", "tối nay nên đi ngủ sớm nhé"),
            ("đang rất vui", "có chuyện gì vui thì kể nghe với"),
            ("vừa hết cảm", "mới khỏi thì nhớ giữ gìn sức khỏe"),
        ])
        return hoi_thoai(
            le_phep(f"{hello}, {q}", x["pa"]),
            da(f"{x['c']} {state}, cảm ơn {x['d']} đã hỏi thăm.", x["pb"]),
            le_phep(f"{react}.", x["pa"]),
        )
    if k == 1:
        x = xh(BAN_BE)
        name, city, (job, place, work) = ten(x["c"]), pick(CITIES), pick(JOBS)
        return hoi_thoai(
            le_phep(f"{pick(['xin lỗi', 'chào ' + x['b'], 'cho ' + x['a'] + ' hỏi'])}, {x['b']} tên là gì?", x["pa"]),
            da(f"{x['c']} tên là {name}, quê ở {city}.", x["pb"]),
            le_phep(f"thế {x['b']} đang làm nghề gì?", x["pa"]),
            da(f"{x['c']} là {job}, hằng ngày {x['c']} {work}.", x["pb"]),
        )
    if k == 2:
        name, age, city, hobby = pick(NAMES), R.randint(19, 45), pick(CITIES), pick(HOBBIES)
        job, place, work = pick(JOBS)
        hello = pick(["xin chào mọi người", "chào cả nhà", "chào các bạn", "xin chào"])
        me = pick(["mình", "em", "tôi"])
        parts = [f"{me} tên là {name}, năm nay {age} tuổi.", f"{me} đến từ {city}.",
                 f"hiện {me} là {job} ở {place}.", f"lúc rảnh {me} thích {hobby}."]
        chosen = [parts[0]] + R.sample(parts[1:], R.randint(2, 3))
        return cap(f"{hello}, {' '.join(chosen)}")
    if k == 3:
        x = xh(BAN_BE)
        name, rel = pick(NAMES), pick(["bạn thân", "đồng nghiệp", "bạn học cũ", "hàng xóm"])
        hobby = pick(HOBBIES)
        return hoi_thoai(
            le_phep(f"giới thiệu với {x['b']}, đây là {name}, {rel} của {x['a']}.", x["pa"]),
            da(f"chào {name}, rất vui được gặp. {x['c']} nghe {x['d']} nhắc đến bạn ấy rồi.", x["pb"]),
            le_phep(f"{name} cũng thích {hobby} lắm đấy.", x["pa"]),
            da(f"hay quá, hôm nào mọi người cùng {hobby} nhé.", x["pb"]),
        )
    x = xh(BAN_BE + NGUOI_LON)
    wish = pick(["đi đường cẩn thận nhé", "nhớ giữ gìn sức khỏe nhé", "ngủ ngon nhé",
                 "làm việc vui vẻ nhé", "cuối tuần vui vẻ nhé"])
    reason = pick(["muộn rồi", "trời sắp mưa", "sắp đến giờ cơm", "mai phải dậy sớm", "còn chút việc"])
    return hoi_thoai(
        le_phep(f"{reason}, {x['a']} xin phép về trước.", x["pa"]),
        da(f"ừ, {x['d']} về đi, {wish}.", False),
        le_phep(f"{x['a']} chào {x['b']}, hẹn gặp lại {pick(FUTURE)}.", x["pa"]),
    )


# =====================================================================
# 5. HỎI ĐÁP ĐỜI THƯỜNG
# =====================================================================

def g_doi_thuong():
    k = R.randrange(7)
    if k == 0:
        x = xh(BAN_BE + NGUOI_LON)
        city, t = pick(CITIES), pick(["hôm nay", "sáng nay", "chiều nay", "tối nay"])
        # buổi tối thì không thể nắng
        w, advice = pick([p for p in WEATHER if t != "tối nay" or not re.search("nắng|nóng|trong xanh", p[0])])
        return hoi_thoai(
            le_phep(pick([f"{t} ở {city} thời tiết thế nào {x['b']}?",
                          f"{x['b']} ơi, {t} chỗ {x['b']} ở {city} trời ra sao?"]), x["pa"]),
            da(f"{t} ở {city} trời {w}, {x['d']} {advice}.", x["pb"]),
            le_phep(pick([f"vâng, {x['a']} nhớ rồi.", f"cảm ơn {x['b']} đã nhắc {x['a']}."])
                    if x["pa"] else f"cảm ơn {x['b']} đã nhắc {x['a']}.", x["pa"]),
        )
    if k == 1:
        x = xh(BAN_BE + GIA_DINH)
        meal = pick(["bữa sáng", "bữa trưa", "bữa tối"])
        food = pick(FOODS if meal == "bữa sáng" else FOODS + HOME_FOODS)
        if R.random() < 0.55:
            return hoi_thoai(
                le_phep(f"{x['b']} ăn {meal} chưa?", x["pa"]),
                da(f"{x['c']} ăn rồi. {meal} hôm nay có {food}, {pick(FOOD_PRAISE)}.", x["pb"]),
                le_phep(pick(["thế thì tốt rồi.", "nghe mà thấy đói quá.",
                              f"hôm nào {x['a']} cũng phải ăn thử."]), x["pa"]),
            )
        return hoi_thoai(
            le_phep(f"{x['b']} ăn {meal} chưa?", x["pa"]),
            da(f"{x['c']} chưa ăn, {x['c']} đang định ăn {food}.", x["pb"]),
            le_phep(f"vậy {x['a']} với {x['b']} cùng ăn nhé.", x["pa"]),
            da(pick([f"được, {x['d']} chờ {x['c']} năm phút.", "hay quá, ăn chung cho vui."]), x["pb"]),
        )
    if k == 2:
        x = xh(BAN_BE + NGUOI_LON)
        h, m = R.randint(1, 12), pick([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
        gio = f"{h} giờ" if m == 0 else (f"{h} giờ rưỡi" if m == 30 and R.random() < 0.5 else f"{h} giờ {m} phút")
        return hoi_thoai(
            le_phep(pick([f"bây giờ là mấy giờ rồi {x['b']}?", f"{x['b']} xem giúp {x['a']} mấy giờ rồi?"]), x["pa"]),
            da(f"bây giờ là {gio}.", x["pb"]),
            le_phep(pick([f"cảm ơn {x['b']}, {x['a']} phải ra bến xe đây.",
                          f"thế thì {x['a']} vẫn còn kịp, cảm ơn {x['b']}.",
                          f"nhanh quá, {x['a']} phải làm cho xong việc đã."]), x["pa"]),
        )
    if k == 3:
        x = xh(BAN_BE)
        job, place, work = pick(JOBS)
        mood, reply = pick([
            ("bận tối mắt", "cố lên, xong việc rồi nghỉ ngơi nhé"),
            ("khá thuận lợi", "thế thì tốt quá, chúc mừng nhé"),
            ("hơi áp lực", "đừng ôm hết một mình, cần gì cứ nói nhé"),
            ("nhiều việc nhưng vui", "làm việc mình thích thì bận cũng đáng"),
        ])
        return hoi_thoai(
            le_phep(f"công việc của {x['b']} ở {place} dạo này thế nào?", x["pa"]),
            da(f"{mood}. ngày nào {x['c']} cũng phải {work}.", x["pb"]),
            le_phep(f"{reply}.", x["pa"]),
        )
    if k == 4:
        x = xh(BAN_BE + NGUOI_LON)
        hobby, freq, feel = pick(HOBBIES), pick(FREQ), pick(FEEL_HOBBY)
        q = pick([f"lúc rảnh {x['b']} thường làm gì?", f"sở thích của {x['b']} là gì?",
                  f"{x['b']} có thói quen gì để giải trí không?"])
        a = pick([f"{x['c']} thích {hobby}, {freq} {x['c']} đều dành thời gian cho việc đó.",
                  f"{freq}, {x['c']} hay {hobby}, nhờ thế mà {feel}.",
                  f"{x['c']} mê {hobby} lắm, làm xong là {feel}."])
        return hoi_thoai(le_phep(q, x["pa"]), da(a, x["pb"]),
                         le_phep(pick(["sở thích hay thật đấy.", f"hôm nào {x['b']} chỉ cho {x['a']} với.",
                                       f"{x['a']} cũng muốn thử xem sao."]), x["pa"]))
    if k == 5:
        x = xh(BAN_BE)
        t, out, city = pick(FUTURE), pick(OUTINGS), pick(CITIES)
        ans = pick([
            (f"{x['c']} rảnh, mấy giờ mình đi?", f"{gio_hen(t)} nhé, {x['a']} sẽ qua đón {x['b']}."),
            (f"tiếc quá, {x['c']} bận mất rồi. để hôm khác nhé.", "không sao, lúc nào rảnh thì báo nhé."),
            (f"được chứ, {x['c']} đang muốn {out} đây.", f"tuyệt, vậy chốt {t} nhé."),
        ])
        return hoi_thoai(le_phep(f"{t} {x['b']} có muốn {out} với {x['a']} không?", x["pa"]),
                         da(ans[0], x["pb"]), le_phep(ans[1], x["pa"]))
    x = xh(BAN_BE + GIA_DINH)
    t, out, feel = pick(PAST), pick(OUTINGS), pick(
        ["vui lắm", "hơi đông người nhưng vui", "rất thoải mái", "mệt nhưng đáng nhớ", "không vui lắm vì trời mưa"])
    who = pick(["với gia đình", "với mấy người bạn", "một mình", "cùng đồng nghiệp", f"với {pick(NAMES)}"])
    return hoi_thoai(le_phep(f"{t} {x['b']} làm gì?", x["pa"]),
                     da(f"{t} {x['c']} {out} {who}.", x["pb"]),
                     le_phep("đi có vui không?", x["pa"]),
                     da(f"{feel}.", x["pb"]))


# =====================================================================
# 6. MÔ TẢ CẢNH, VẬT, NGƯỜI
# =====================================================================

SKY = {
    "buổi sáng": ["mặt trời vừa nhô lên", "sương sớm còn đọng trên lá", "nắng mai trải vàng khắp nơi"],
    "buổi chiều": ["hoàng hôn nhuộm đỏ chân trời", "nắng nhạt dần", "gió mát thổi nhè nhẹ"],
}
# Chi tiết cảnh hợp với cả buổi sáng lẫn buổi chiều
SCENES = {
    "làng quê": ["cánh đồng lúa rì rào trong gió", "lũy tre xanh bao quanh xóm nhỏ", "đàn vịt bơi dưới ao",
                 "con đường đất uốn quanh bờ ruộng", "mái ngói đỏ thấp thoáng sau vườn cây", "hàng cau thẳng tắp"],
    "bãi biển": ["sóng vỗ rì rào vào bờ cát", "hàng dừa nghiêng mình trước gió", "vài chiếc thuyền neo ngoài xa",
                 "trẻ con xây lâu đài cát", "không khí thoảng vị mặn của biển", "du khách đi dạo dọc mép nước"],
    "công viên": ["các cụ già tập dưỡng sinh", "trẻ em nô đùa bên cầu trượt", "hồ nước phẳng lặng như gương",
                  "hàng ghế đá nằm dưới bóng cây", "những luống hoa đủ màu khoe sắc", "vài người chạy bộ quanh hồ"],
    "khu chợ": ["các quầy rau xanh mướt", "người bán hàng mời chào rôm rả", "mùi bánh rán thơm lừng",
                "những rổ trái cây đầy ắp", "xe máy đi lại nườm nượp", "tiếng trả giá vang khắp nơi"],
    "sân trường": ["lá cờ đỏ bay phấp phới", "cây phượng tỏa bóng mát", "học sinh đá cầu ríu rít",
                   "dãy lớp học sơn màu vàng", "tiếng trống trường vang lên", "mấy bạn ngồi đọc sách dưới gốc bàng"],
    "vùng núi": ["mây trắng vắt ngang sườn đồi", "ruộng bậc thang xếp tầng tầng", "dòng suối chảy róc rách",
                 "nhà sàn nằm nép bên rừng", "tiếng chim hót vọng trong thung lũng", "con dốc quanh co dẫn lên bản"],
}
# (tên đồ vật, chất liệu, công dụng, chỗ để)
OBJECTS = [
    ("chiếc đèn bàn", "nhựa|kim loại|gỗ", "chiếu sáng khi học bài", "trên bàn học"),
    ("cái ba lô", "vải dù|vải bạt|da", "đựng sách vở và đồ dùng", "cạnh cửa ra vào"),
    ("chiếc cốc", "sứ|thủy tinh|thép không gỉ", "uống nước", "trên bàn ăn"),
    ("cái ghế", "gỗ|nhựa|mây", "ngồi nghỉ", "ngoài hiên"),
    ("chiếc ô", "vải dù|vải chống nước", "che mưa che nắng", "trong góc nhà"),
    ("cái hộp bút", "vải|nhựa|thiếc", "đựng bút và thước", "trong cặp sách"),
    ("chiếc đồng hồ", "gỗ|kim loại|nhựa", "xem giờ", "trên tường phòng khách"),
    ("cái làn", "mây|tre|nhựa", "đựng rau khi đi chợ", "trong bếp"),
    ("chiếc mũ", "vải|len|cói", "che đầu khi ra đường", "trên giá treo"),
    ("cái tủ nhỏ", "gỗ|nhựa|sắt", "cất đồ cho gọn gàng", "cạnh giường"),
]
COLORS = split("đỏ|xanh dương|xanh lá|vàng|trắng|đen|tím|hồng|xám|cam|nâu|kem|xanh ngọc|đỏ đô")
OBJ_NOTE = split(
    "trông vẫn còn rất mới|đã hơi cũ nhưng dùng tốt|được giữ gìn cẩn thận|nhỏ gọn và tiện lợi|"
    "là quà sinh nhật năm ngoái|mua ở chợ gần nhà|rất bền|có hình ngôi sao nhỏ ở góc"
)
ANIMALS = [
    ("con mèo", "bộ lông mềm mượt|đôi mắt tròn xoe|cái đuôi dài", "nằm sưởi nắng|đùa với cuộn len|liếm bộ lông|rình con bướm"),
    ("con chó", "đôi tai vểnh|cái đuôi ngoáy tít|bộ lông xù", "chạy quanh sân|nằm canh cửa|gặm quả bóng|mừng chủ về"),
    ("con thỏ", "đôi tai dài|bộ lông mịn|cái đuôi ngắn", "gặm cà rốt|nhảy trên bãi cỏ|nấp trong chuồng"),
    ("con gà trống", "cái mào đỏ|bộ lông óng ánh|đôi chân khỏe", "bới đất tìm giun|gáy vang|đi quanh vườn"),
    ("con cá vàng", "cái đuôi xòe như quạt|đôi mắt lồi|lớp vảy óng ánh", "bơi trong bể|đớp thức ăn|lượn quanh đám rong"),
]


def g_mo_ta():
    k = R.randrange(4)
    if k == 0:
        place, items = pick(list(SCENES.items()))
        t = pick(list(SKY))
        a, b, c = R.sample(items, 3)
        desc = cap(f"{t} ở {place}, {pick(SKY[t])}. {a}. {b}, còn {c}.")
        if R.random() < 0.5:
            return desc
        x = xh(BAN_BE + NGUOI_LON)
        return hoi_thoai(le_phep(f"{x['b']} tả giúp {x['a']} cảnh {place} vào {t} được không?", x["pa"]),
                         da(desc, x["pb"]))
    if k == 1:
        obj, mats, use, where = pick(OBJECTS)
        mat, color, note = pick(split(mats)), pick(COLORS), pick(OBJ_NOTE)
        x = xh(BAN_BE + GIA_DINH)
        if R.random() < 0.4:
            return cap(f"{obj} của {pick(NAMES)} màu {color}, làm bằng {mat}, {note}. "
                       f"bạn ấy thường để nó {where} và dùng để {use}.")
        return hoi_thoai(
            le_phep(f"{obj} của {x['b']} trông thế nào?", x["pa"]),
            da(f"nó màu {color}, làm bằng {mat}, {note}.", x["pb"]),
            le_phep(f"{x['b']} dùng nó để làm gì?", x["pa"]),
            da(f"{x['c']} dùng để {use}, bình thường {x['c']} để {where}.", x["pb"]),
        )
    if k == 2:
        who, hair, extra, act = pick([
            ("bé", "tóc buộc hai bên|tóc cắt ngắn ngang tai|tóc xoăn nhẹ", "đôi má phúng phính|nụ cười sún răng|đôi mắt to tròn",
             "tô màu|chơi xếp hình|hát líu lo|đuổi theo quả bóng"),
            ("anh", "tóc cắt ngắn gọn gàng|tóc hơi xoăn|tóc húi cua", "dáng người cao ráo|nụ cười hiền|đôi vai rộng",
             "sửa xe đạp|tưới cây|đọc báo|nấu cơm"),
            ("chị", "mái tóc dài đen mượt|tóc ngắn ngang vai|tóc búi cao", "dáng người mảnh mai|giọng nói dịu dàng|đôi mắt sáng",
             "cắm hoa|làm bánh|đọc sách|tập đàn"),
            ("bà", "mái tóc bạc trắng|tóc búi gọn sau gáy|mái tóc điểm bạc", "nụ cười móm mém|đôi mắt hiền từ|đôi bàn tay chai sạn",
             "nhặt rau|đan áo|kể chuyện cho cháu|têm trầu"),
        ])
        name = pick(NAMES) if who == "bé" else ten(who)
        where = pick(["trong sân", "bên hiên nhà", "ở phòng khách", "dưới gốc cây", "cạnh cửa sổ"])
        desc = cap(f"{who} {name} có {pick(split(hair))} và {pick(split(extra))}. "
                   f"{pick(['lúc này', 'bây giờ', 'chiều nay'])} {who} {name} đang {pick(split(act))} {where}.")
        if R.random() < 0.45:
            return desc
        x = xh(BAN_BE)
        return hoi_thoai(le_phep(f"{who} {name} trông ra sao hả {x['b']}?", x["pa"]), da(desc, x["pb"]))
    ani, looks, acts = pick(ANIMALS)
    x = xh(BAN_BE + GIA_DINH + NGUOI_LON)
    color = pick(["màu trắng", "màu vàng", "màu đen", "màu nâu", "đốm trắng đen", "màu xám"])
    if ani == "con cá vàng":
        color = pick(["màu cam", "màu đỏ", "màu vàng óng", "đốm đỏ trắng"])
    look, act, name = pick(split(looks)), pick(split(acts)), pick(["Miu", "Bông", "Mực", "Vàng", "Na", "Đốm", "Sữa", "Bơ"])
    return hoi_thoai(
        le_phep(f"nhà {x['b']} có nuôi con vật nào không?", x["pa"]),
        da(f"có, nhà {x['c']} nuôi một {ani} {color} tên là {name}. nó có {look}.", x["pb"]),
        le_phep(f"{name} hay làm gì?", x["pa"]),
        da(f"nó thích {act}, nhìn đáng yêu lắm.", x["pb"]),
    )


# =====================================================================
# 7. TÌNH HUỐNG GIAO TIẾP
# =====================================================================

# (mặt hàng, đơn vị, giá thấp, giá cao) - giá tính bằng nghìn đồng
GOODS = [
    ("cam", "cân", 20, 45), ("xoài", "cân", 25, 60), ("táo", "cân", 40, 90), ("cà chua", "cân", 12, 30),
    ("khoai lang", "cân", 15, 30), ("gạo", "cân", 16, 35), ("trứng gà", "chục", 28, 45), ("rau muống", "bó", 5, 15),
    ("vở", "quyển", 6, 18), ("bút bi", "chiếc", 3, 10), ("áo phông", "chiếc", 70, 200), ("khăn mặt", "chiếc", 15, 45),
    ("hoa hồng", "bông", 4, 12), ("bánh bao", "cái", 10, 22), ("sữa tươi", "hộp", 6, 12),
]
# (triệu chứng, câu hỏi thêm, trả lời, lời khuyên)
SYMPTOMS = [
    ("bị đau họng", "có sốt không", "chỉ hơi rát khi nuốt", "nên súc miệng nước muối ấm và uống đủ nước"),
    ("bị sổ mũi", "có ho không", "thỉnh thoảng ho nhẹ", "nên giữ ấm và nghỉ ngơi"),
    ("bị đau đầu", "ngủ có đủ giấc không", "mấy hôm nay ngủ rất ít", "nên ngủ sớm và bớt nhìn màn hình"),
    ("bị đau bụng", "đã ăn gì lạ không", "tối qua ăn hàng ngoài đường", "nên ăn đồ mềm, uống nước ấm"),
    ("bị mỏi mắt", "làm việc với máy tính nhiều không", "ngày nào cũng hơn tám tiếng", "cứ một lúc lại nên nhìn ra xa cho mắt nghỉ"),
    ("bị đau lưng", "có hay ngồi lâu không", "ngồi gần như cả ngày", "nên đứng dậy vận động sau mỗi giờ làm"),
    ("bị ho", "ho lâu chưa", "mới bắt đầu thôi", "nên uống nước ấm và tránh đồ lạnh"),
    ("bị khó ngủ", "có uống cà phê buổi tối không", "tối nào cũng uống một cốc", "nên bỏ cà phê buổi tối và đi ngủ đúng giờ"),
]
PLACES_GO = split(
    "bưu điện|bến xe|nhà ga|chợ trung tâm|bệnh viện|hiệu thuốc|ngân hàng|thư viện|công viên|"
    "bảo tàng|trường tiểu học|siêu thị|cây xăng|khách sạn|nhà sách|ủy ban phường|bãi gửi xe"
)
LANDMARKS = split("ngã tư đầu tiên|ngã ba phía trước|cột đèn đỏ|cây đa lớn|hiệu bánh mì|cây cầu nhỏ|vòng xuyến|cổng chợ")


def g_tinh_huong():
    k = R.randrange(6)
    if k == 0:   # mua hàng
        item, unit, lo, hi = pick(GOODS)
        price, qty = R.randint(lo, hi), R.randint(2, 6)
        total = price * qty
        x = xh([t for t in BAN_BE if t[1] in ("anh", "chị", "em")] + NGUOI_LON)
        turns = [
            le_phep(f"{x['b']} ơi, {item} bán thế nào?", x["pa"]),
            da(f"{item} giá {tien(price)} một {unit}, {x['d']} lấy bao nhiêu?", x["pb"]),
            le_phep(f"{x['b']} lấy cho {x['a']} {qty} {unit}.", x["pa"]),
            da(f"của {x['d']} hết {tien(total)}.", x["pb"]),
        ]
        if R.random() < 0.4:
            off = min(pick([1, 2, 3, 5]), total - 1)
            turns += [le_phep(f"{x['b']} bớt cho {x['a']} một chút được không?", x["pa"]),
                      da(f"thôi được, {x['c']} lấy {tien(total - off)} thôi.", x["pb"])]
        else:
            turns += [le_phep(pick([f"{x['a']} gửi tiền {x['b']}.", f"{x['a']} chuyển khoản được không?"]), x["pa"]),
                      da(f"được, {x['c']} cảm ơn {x['d']} nhé.", x["pb"])]
        return hoi_thoai(*turns)
    if k == 1:   # gọi món
        food, drink = pick(FOODS), pick(DRINKS)
        n1, n2 = R.randint(1, 4), R.randint(1, 4)
        p1, p2 = R.randrange(25, 70, 5), R.randrange(5, 40, 5)
        note = pick(["không cho hành", "ít cay thôi", "thêm nhiều rau", "nước dùng để riêng", "cho ít đường vào đồ uống"])
        me, you = pick(["anh", "chị"]), "em"
        return hoi_thoai(
            f"em ơi, cho {me} {n1} suất {food} và {n2} cốc {drink}.",
            f"dạ, {me} có dặn thêm gì không ạ?",
            f"{note} giúp {me} nhé.",
            f"dạ vâng, {me} đợi {you} một lát ạ.",
            f"tính tiền giúp {me}.",
            f"dạ, {food} {p1} nghìn một suất, {drink} {p2} nghìn một cốc, tổng cộng là {tien(n1 * p1 + n2 * p2)} ạ.",
        )
    if k == 2:   # hỏi đường
        x = xh([t for t in BAN_BE if t[4]] + NGUOI_LON)
        dest, mark = pick(PLACES_GO), pick(LANDMARKS)
        side = pick(["trái", "phải"])
        dist = pick([100, 200, 300, 400, 500, 700, 800])
        return hoi_thoai(
            le_phep(f"{x['b']} cho {x['a']} hỏi đường đến {dest} đi lối nào", x["pa"]) + "?",
            f"{x['d']} đi thẳng đến {mark} rồi rẽ {side}, đi thêm khoảng {dist} mét là thấy.",
            le_phep(f"{dest} nằm bên tay nào", x["pa"]) + "?",
            f"nằm bên tay {pick(['trái', 'phải'])}, {pick(['có biển rất to', 'ngay cạnh một quán nước', 'đối diện hàng cây xanh', 'cổng sơn màu vàng'])}.",
            le_phep(f"{x['a']} cảm ơn {x['b']} nhiều", x["pa"]) + ".",
        )
    if k == 3:   # khám bệnh
        sym, q, ans, advice = pick(SYMPTOMS)
        pt = pick(["anh", "chị", "bác", "cháu", "em"])
        me = {"cháu": "cháu", "em": "em"}.get(pt, "tôi")
        doc = "bác sĩ"
        days = R.randint(1, 5)
        return hoi_thoai(
            f"thưa {doc}, {me} {sym} {days} ngày nay rồi.",
            f"{pt} {q}?",
            f"dạ, {ans}.",
            f"{pt} {advice}. nếu vài hôm nữa không đỡ hoặc nặng hơn thì {pt} quay lại khám nhé.",
            f"vâng, {me} cảm ơn {doc}.",
        )
    if k == 4:   # đặt phòng
        nights, price = R.randint(2, 7), R.randrange(250, 900, 50)
        city, me = pick(CITIES), pick(["anh", "chị"])
        room = pick(["phòng đơn", "phòng đôi", "phòng gia đình"])
        view = pick(["có cửa sổ nhìn ra phố", "yên tĩnh ở tầng cao", "gần thang máy", "có ban công"])
        return hoi_thoai(
            f"{me} muốn đặt một {room} ở {city} trong {nights} đêm.",
            f"dạ, {room} giá {tien(price)} một đêm, {nights} đêm là {tien(price * nights)} ạ.",
            f"cho {me} phòng {view} được không?",
            f"dạ được, em sẽ ghi chú lại. {me} cho em xin tên ạ.",
            f"{me} tên là {ten(me)}.",
            "dạ em đã giữ phòng rồi ạ.",
        )
    # đi xe
    dest, me, fare = pick(PLACES_GO), pick(["anh", "chị", "cô", "chú"]), R.randrange(15, 120, 5)
    mins = R.randint(5, 30)
    return hoi_thoai(
        f"cho {me} đến {dest} {pick(['ở gần đây', 'trên đường lớn', 'phía bên kia sông', 'ở trung tâm'])} nhé.",
        f"dạ vâng, đi mất khoảng {mins} phút, giá {tien(fare)} ạ.",
        pick([f"được, {me} đang hơi vội.", f"được, cứ đi cẩn thận là {me} yên tâm.", f"ừ, đi đường nào ít tắc nhé."]),
        f"dạ, {me} đội mũ bảo hiểm vào rồi mình đi ạ.",
    )


# =====================================================================
# 8. TRẺ EM: ĐỌC TIẾNG, ĐẾM SỐ, TOÁN NHỎ
# =====================================================================

# chữ, âm đầu, vần, tiếng chưa dấu, thanh
SPELL = [tuple(x.split(",")) for x in (
    "bà,bờ,a,ba,huyền|bá,bờ,a,ba,sắc|bố,bờ,ô,bô,sắc|bé,bờ,e,be,sắc|bò,bờ,o,bo,huyền|mẹ,mờ,e,me,nặng|"
    "má,mờ,a,ma,sắc|mũ,mờ,u,mu,ngã|cá,cờ,a,ca,sắc|cò,cờ,o,co,huyền|cỏ,cờ,o,co,hỏi|gà,gờ,a,ga,huyền|"
    "lá,lờ,a,la,sắc|hổ,hờ,ô,hô,hỏi|hè,hờ,e,he,huyền|đá,đờ,a,đa,sắc|đỗ,đờ,ô,đô,ngã|tủ,tờ,u,tu,hỏi|"
    "vở,vờ,ơ,vơ,hỏi|võ,vờ,o,vo,ngã|nụ,nờ,u,nu,nặng|lợn,lờ,ơn,lơn,nặng|bàn,bờ,an,ban,huyền|"
    "mèo,mờ,eo,meo,huyền|kẹo,ca,eo,keo,nặng|sách,sờ,ach,sach,sắc|bút,bờ,ut,but,sắc"
).split("|")]
KID_THINGS = split("quả táo|cái kẹo|quyển vở|viên bi|bông hoa|cái bánh|quả bóng|chiếc bút|con tem|quả cam|hình dán")
SOUNDS = [("mèo", "meo meo"), ("chó", "gâu gâu"), ("vịt", "cạc cạc"), ("gà trống", "ò ó o"),
          ("bò", "ụm bò"), ("lợn", "ụt ịt"), ("dê", "be be"), ("ếch", "ộp oạp"), ("chim sẻ", "chích chích")]
FRUIT_COLOR = [("lá cây non", "xanh"), ("quả chuối chín", "vàng"), ("quả cà chua chín", "đỏ"),
               ("hạt than", "đen"), ("bông hoa loa kèn", "trắng"), ("quả cam chín", "cam")]
SHAPES = [("tam giác", 3), ("vuông", 4), ("chữ nhật", 4), ("ngũ giác", 5), ("lục giác", 6)]


def _num(n):
    """Viết số bằng chữ số hoặc bằng chữ."""
    return so_chu(n) if R.random() < 0.5 else str(n)


def g_tre_em():
    k = R.choices(range(5), weights=[40, 35, 13, 6, 6])[0]
    me, kid = pick([("cô", "con"), ("mẹ", "con"), ("thầy", "em"), ("bố", "con"), ("chị", "em")])
    praise = pick(["con giỏi quá!", "đúng rồi, giỏi lắm!", "chính xác!", "hoan hô, đúng rồi!"]).replace("con", kid)
    if k == 0:   # toán
        op = R.choice(["cong", "tru", "nhan", "chia"])
        if op == "cong":
            a, b = R.randint(1, 60), R.randint(1, 39)
            res, word, verb = a + b, "cộng", pick(["được cho thêm", "mua thêm", "nhặt thêm được"])
        elif op == "tru":
            a = R.randint(3, 99)
            b = R.randint(1, a - 1)
            res, word, verb = a - b, "trừ", pick(["cho bạn", "tặng em", "cất vào hộp"])
        elif op == "nhan":
            a, b = R.randint(2, 9), R.randint(2, 10)
            res, word = a * b, "nhân"
        else:
            b, res = R.randint(2, 9), R.randint(2, 10)
            a, word = b * res, "chia"
        if R.random() < 0.4:
            q = pick([f"{_num(a)} {word} {_num(b)} bằng mấy?", f"{kid} tính giúp {me}: {a} {word} {b} bằng bao nhiêu?",
                      f"đố {kid} biết {_num(a)} {word} {_num(b)} được bao nhiêu?"])
            return hoi_thoai(q, f"{a} {word} {b} bằng {res}, tức là {so_chu(res)}.", praise)
        name, thing = pick(NAMES), pick(KID_THINGS)
        unit = thing.split()[0]
        if op in ("cong", "tru"):
            cach = "còn lại" if op == "tru" else "có tất cả"
            dau = "trừ" if op == "tru" else "cộng"
            q = f"{name} có {a} {thing}, rồi {name} {verb} {b} {unit}. hỏi {name} {cach} mấy {unit}?"
            ans = f"{name} {cach} {res} {thing}, vì {a} {dau} {b} bằng {res}."
        elif op == "nhan":
            q = f"có {a} hộp, mỗi hộp đựng {b} {thing}. hỏi có tất cả mấy {unit}?"
            ans = f"có tất cả {res} {thing}, vì {b} nhân {a} bằng {res}."
        else:
            q = f"{name} chia đều {a} {thing} cho {b} bạn. hỏi mỗi bạn được mấy {unit}?"
            ans = f"mỗi bạn được {res} {thing}, vì {a} chia {b} bằng {res}."
        return hoi_thoai(q, ans, praise)
    if k == 1:   # đếm và so sánh
        m = R.randrange(4)
        if m == 0:
            start, length = R.randint(1, 90), R.randint(4, 8)
            step = pick([1, 1, 1, 2, 5, 10])
            nums = [start + i * step for i in range(length)]
            back = R.random() < 0.3
            if back:
                nums.reverse()
            how = "" if step == 1 else f", mỗi lần cách {so_chu(step)} đơn vị,"
            return hoi_thoai(f"{kid} đếm {'ngược ' if back else ''}từ {nums[0]} đến {nums[-1]}{how} cho {me} nghe nào.",
                             ", ".join(so_chu(n) for n in nums) + ".", praise)
        if m == 1:
            n, after = R.randint(2, 998), R.random() < 0.5
            return hoi_thoai(f"số liền {'sau' if after else 'trước'} số {n} là số nào?",
                             f"số liền {'sau' if after else 'trước'} số {n} là {n + 1 if after else n - 1}.", praise)
        if m == 2:
            a, b = R.sample(range(1, 500), 2)
            return hoi_thoai(f"{kid} ơi, {a} và {b}, số nào lớn hơn?", f"số {max(a, b)} lớn hơn số {min(a, b)}.", praise)
        n = R.randint(2, 999)
        return hoi_thoai(f"số {n} là số chẵn hay số lẻ?",
                         f"{n} là số {'chẵn' if n % 2 == 0 else 'lẻ'}, vì chữ số cuối là {so_chu(n % 10)}.", praise)
    if k == 2:   # đánh vần
        word, onset, rime, base, tone = pick(SPELL)
        chain = f"{onset} - {rime} - {base} - {tone} - {word}"
        q = pick([f"chữ “{word}” đánh vần thế nào?", f"{kid} đánh vần tiếng “{word}” cho {me} nghe nào.",
                  f"{me} ơi, tiếng “{word}” đọc làm sao?", f"tiếng “{word}” có thanh gì?"])
        if "thanh gì" in q:
            return hoi_thoai(q, f"tiếng “{word}” có thanh {tone}.", praise)
        return hoi_thoai(q, f"{chain}.", pick(["đọc to và rõ lắm!", "đúng rồi đấy!", praise]))
    if k == 3:
        if R.random() < 0.5:
            animal, sound = pick(SOUNDS)
            return hoi_thoai(pick([f"con {animal} kêu thế nào?", f"{kid} bắt chước tiếng con {animal} nào."]),
                             f"con {animal} kêu {sound}.", praise)
        thing, color = pick(FRUIT_COLOR)
        return hoi_thoai(f"{thing} có màu gì?", f"{thing} có màu {color}.", praise)
    shape, sides = pick(SHAPES)
    return hoi_thoai(f"hình {shape} có mấy cạnh?", f"hình {shape} có {so_chu(sides)} cạnh.", praise)


# =====================================================================
# 9. SLANG, TEENCODE, LỖI CHÍNH TẢ
# =====================================================================

# (từ lóng, nghĩa)
SLANG_MEAN = [
    ("ko", "không"), ("k", "không"), ("đc", "được"), ("j", "gì"), ("ik", "đi"), ("okê", "đồng ý"),
    ("vs", "với"), ("bít", "biết"), ("thui", "thôi"), ("iu", "yêu"), ("hum", "hôm"), ("khum", "không"),
    ("bá đạo", "rất giỏi, rất ấn tượng"), ("xịn sò", "chất lượng tốt, sang"), ("toang", "hỏng việc"),
    ("chill", "thư giãn, thoải mái"), ("đỉnh", "xuất sắc"), ("chằm zn", "buồn chán, mệt mỏi"),
    ("flex", "khoe khoang"), ("cạn lời", "không biết nói gì"), ("u là trời", "trời ơi"),
    ("nhiu", "bao nhiêu"), ("ib", "nhắn tin riêng"), ("cmt", "bình luận"), ("rep", "trả lời tin nhắn"),
]
SLANG_TALK = [
    ("bộ phim này bá đáo thật, {b} xem chưa?", "{c} chưa xem, nghe {d} khen thế chắc phải xem thử."),
    ("cái áo mới của {a} xịn sò không?", "đẹp đấy, màu rất hợp với {d}."),
    ("toang rồi, {a} quên làm bài tập rồi.", "bình tĩnh, còn thời gian thì {d} làm luôn đi."),
    ("hôm nay {a} chằm zn quá, không muốn làm gì hết.", "mệt thì nghỉ một lát, uống cốc nước rồi tính tiếp."),
    ("cuối tuần đi chill không?", "okê, {c} cũng đang muốn thư giãn."),
    ("u là trời, món này đỉnh quá!", "ngon thế à? hôm nào dẫn {c} đi ăn với."),
    ("ib cho {a} địa chỉ quán nhé.", "okê, lát {c} nhắn cho."),
    ("{b} rep tin nhắn chậm quá đó.", "xin lỗi nhé, lúc nãy {c} đang bận."),
    ("nghe {b} hát mà {a} cạn lời luôn.", "hay quá hay dở quá vậy? nói thật cho {c} biết đi."),
    ("lại flex điểm mười nữa hả?", "vui quá nên {c} khoe một chút thôi mà."),
]


def g_slang():
    k = R.choices(range(3), weights=[75, 17, 8])[0]
    if k == 0:   # câu đời thường viết kiểu teen (chỉ lượt A)
        base = R.choice([_base_hen, _base_hoi])
        return base(noise=viet_teen)
    if k == 1:
        x = xh(BAN_BE)
        q, a = pick(SLANG_TALK)
        noise = viet_teen if R.random() < 0.5 else None
        return hoi_thoai(q.format(**x), a.format(**x), noise=noise)
    x = xh(BAN_BE)
    s, m = pick(SLANG_MEAN)
    q = pick([f"từ “{s}” nghĩa là gì?", f"{x['b']} ơi, “{s}” là gì vậy?",
              f"{x['a']} thấy người ta viết “{s}”, nghĩa là sao?", f"“{s}” hiểu thế nào cho đúng?"])
    return hoi_thoai(q, f"“{s}” là cách nói tắt hoặc nói kiểu giới trẻ, có nghĩa là {m}.")


SKILLS = split("bơi|nấu ăn|vẽ tranh|chơi cờ|đan len|làm bánh|chơi đàn ghi ta|chơi cầu lông|chụp ảnh|gấp giấy")


def _base_hen(noise):
    x = xh(BAN_BE)
    t, out = pick(FUTURE), pick(OUTINGS)
    h = gio_hen(t)
    q = pick([f"{t} {x['b']} có muốn {out} với {x['a']} không?", f"{t} rảnh thì {out} đi, được không?",
              f"{x['a']} muốn {out} quá, {t} đi với {x['a']} nhé?", f"{t} {out} luôn đi, {x['b']} thấy sao?"])
    a = pick([f"được chứ, {h} {x['c']} qua đón {x['d']} nhé.", f"tiếc quá, {t} {x['c']} bận rồi, để hôm khác nhé.",
              f"đồng ý, {x['c']} cũng đang muốn {out}. hẹn {x['d']} lúc {h}."])
    return hoi_thoai(q, da(a, x["pb"]), noise=noise)


def _base_hoi(noise):
    x = xh(BAN_BE)
    hobby, food, drink, city = pick(HOBBIES), pick(FOODS), pick(DRINKS), pick(CITIES)
    skill = pick(SKILLS)
    w, advice = pick(WEATHER)
    q, a = pick([
        (f"{x['b']} đang làm gì vậy?", f"{x['c']} đang {hobby}, còn {x['d']} thì sao?"),
        (f"{x['b']} thích ăn gì nhất?", f"{x['c']} thích nhất là {food}, ăn mãi không chán."),
        (f"{x['b']} muốn uống gì không?", f"cho {x['c']} một cốc {drink} nhé, cảm ơn {x['d']}."),
        (f"trời ở {city} bây giờ thế nào rồi?", f"trời đang {w}, {x['d']} {advice}."),
        (f"{x['b']} biết {skill} không?", f"{x['c']} biết một chút thôi, {x['d']} muốn học cùng không?"),
        (f"hôm nay {x['a']} buồn quá, không biết làm gì.",
         f"thử {hobby} xem, hoặc kể cho {x['c']} nghe có chuyện gì nhé."),
        (f"{x['b']} ăn cơm chưa, {x['a']} đói quá rồi.", f"{x['c']} chưa ăn, hay mình đi ăn {food} luôn đi."),
    ])
    return hoi_thoai(q, da(a, x["pb"]), noise=noise)


# (sai, đúng, câu ví dụ có chỗ {w})
SPELLING = [
    ("xử dụng", "sử dụng", "{n} biết {w} máy tính"), ("bổ xung", "bổ sung", "{n} cần {w} hồ sơ"),
    ("chuẩn đoán", "chẩn đoán", "bác sĩ {n} đang {w} bệnh"), ("sát nhập", "sáp nhập", "hai lớp của {n} sẽ {w}"),
    ("xúc tích", "súc tích", "bài văn của {n} rất {w}"), ("sáng lạng", "xán lạn", "tương lai của {n} rất {w}"),
    ("chỉnh chu", "chỉn chu", "{n} ăn mặc rất {w}"), ("sơ xuất", "sơ suất", "{n} xin lỗi vì {w} này"),
    ("lãng mạng", "lãng mạn", "bộ phim {n} xem rất {w}"), ("trao chuốt", "trau chuốt", "{n} viết câu rất {w}"),
    ("cọ sát", "cọ xát", "{n} muốn được {w} thực tế"), ("đường xá", "đường sá", "{w} ở quê {n} đã đẹp hơn"),
    ("vô hình chung", "vô hình trung", "{n} {w} làm bạn buồn"), ("giành cho", "dành cho", "món quà này {w} {n}"),
    ("suất sắc", "xuất sắc", "{n} đạt thành tích {w}"), ("xắp xếp", "sắp xếp", "{n} đang {w} đồ đạc"),
    ("chia sẽ", "chia sẻ", "{n} thích {w} với bạn bè"), ("sẳn sàng", "sẵn sàng", "{n} đã {w} lên đường"),
]


def g_chinh_ta():
    k = R.choices(range(3), weights=[65, 20, 15])[0]
    if k == 0:   # người hỏi gõ lỗi, trả lời viết chuẩn
        base = R.choice([_base_hen, _base_hoi])
        return base(noise=viet_sai)
    x = xh(BAN_BE + NGUOI_LON)
    if k == 1:   # thêm dấu
        food, name = pick(FOODS), pick(NAMES)
        s = cap(pick([f"{pick(FUTURE)} {name} sẽ {pick(OUTINGS)} cùng gia đình.",
                      f"{name} đang {pick(HOBBIES)} ở {pick(CITIES)}.",
                      f"{pick(PAST)} {name} đã ăn {food} rất ngon.",
                      f"{name} muốn uống một cốc {pick(DRINKS)}."]))
        q = pick([f"{x['b']} thêm dấu giúp {x['a']} câu này", "viết lại câu sau cho có dấu",
                  f"{x['a']} gõ không dấu, {x['b']} sửa giúp", "câu này đọc là gì"])
        return hoi_thoai(f"{q}: “{bo_dau(s).lower()}”", f"câu có dấu là: “{s}”")
    sai, dung, mau = pick(SPELLING)
    name = pick(NAMES)
    wrong, right = cap(mau.format(w=sai, n=name)), cap(mau.format(w=dung, n=name))
    q = pick([f"câu “{wrong}” có lỗi chính tả không?", f"{x['b']} kiểm tra giúp {x['a']} câu “{wrong}” với.",
              f"viết “{sai}” hay “{dung}” mới đúng?"])
    if q.startswith("viết “"):
        return hoi_thoai(q, f"viết đúng là “{dung}”. ví dụ: “{right}.”")
    return hoi_thoai(q, f"có lỗi ở chữ “{sai}”, phải viết là “{dung}”. câu đúng: “{right}.”")


# =====================================================================
# 10. CÂU PHỨC, CÂU GHÉP, PHỦ ĐỊNH, CẢM THÁN
# =====================================================================

# Mỗi nhóm: (các nguyên nhân, các kết quả hợp lý)
CAUSE = [
    ("trời mưa to|đường bị ngập|bão đang đến gần", "ở lại nhà cả ngày|phải hoãn chuyến đi|đến chỗ hẹn muộn|không ra ngoài nữa"),
    ("thức khuya làm việc|ngủ không đủ giấc|phải dậy từ tờ mờ sáng", "thấy rất buồn ngủ|khó tập trung|ngáp suốt buổi|uống thêm một cốc cà phê"),
    ("chăm chỉ ôn bài|chuẩn bị rất kỹ|luyện tập đều đặn", "làm bài rất tốt|tự tin hơn hẳn|được mọi người khen|đạt kết quả cao"),
    ("xe bị hỏng giữa đường|điện thoại hết pin|quên đặt chuông báo thức", "đến muộn|lỡ cuộc hẹn|phải xin lỗi mọi người"),
    ("vừa nhận lương|được thưởng cuối năm|để dành đủ tiền", "mua quà cho bố mẹ|đãi bạn bè một bữa|mua một chiếc xe đạp mới"),
]
COND = [
    ("trời nắng đẹp", "đi dã ngoại|phơi chăn màn|ra công viên chơi"),
    ("được nghỉ phép", "về thăm quê|đi du lịch|dọn lại nhà cửa|ngủ một giấc thật dài"),
    ("xong việc sớm", "nấu một bữa ngon|đi tập thể dục|ghé nhà sách|gọi điện cho mẹ"),
    ("có thời gian", "học thêm ngoại ngữ|trồng vài chậu hoa|đọc hết cuốn sách|đi thăm bạn cũ"),
]
CONCESS = [
    ("trời rất lạnh", "vẫn dậy sớm chạy bộ|vẫn đi làm đúng giờ|vẫn ra chợ mua rau"),
    ("công việc bận rộn", "vẫn dành thời gian cho gia đình|vẫn đọc sách mỗi tối|vẫn tập thể dục đều"),
    ("bài toán rất khó", "không chịu bỏ cuộc|vẫn kiên nhẫn làm đến cùng|vẫn cố tìm cách giải"),
    ("nhà ở xa trường", "chưa bao giờ đi học muộn|vẫn đạp xe đến lớp|không hề than vãn"),
]
NEG = [
    ("không thích ăn cay", "thích đồ ngọt"), ("không biết bơi", "đang đăng ký lớp học bơi"),
    ("chưa làm xong bài", "đã làm được một nửa"), ("không xem phim kinh dị", "chỉ xem phim hài"),
    ("không uống được cà phê", "thường uống trà"), ("chưa từng đi máy bay", "rất muốn thử một lần"),
    ("không hay thức khuya", "thường ngủ trước mười một giờ"), ("không giận bạn", "chỉ hơi buồn một chút"),
]
EXCL = split(
    "cảnh hoàng hôn đẹp|bát canh này thơm|em bé này đáng yêu|bầu trời hôm nay xanh|con đường này đông|"
    "bài hát này hay|quả xoài này ngọt|ngọn núi kia cao|chiếc áo này đẹp|hôm nay trời lạnh|"
    "vườn hoa này rực rỡ|câu chuyện này cảm động|bức tranh này sống động|dòng suối này trong"
)


def g_cau_phuc():
    k = R.randrange(5)
    name = pick(NAMES)
    who = pick(["bạn " + name, "anh " + pick(MALE_NAMES), "chị " + pick(FEMALE_NAMES), name, "mình"])
    t = pick(["hôm qua", "tuần trước", "sáng nay", "tối qua", "hôm thứ hai", "đợt này", "dạo này", "hôm ấy"])
    if k == 0:
        cs, rs = pick(CAUSE)
        c, res = pick(split(cs)), pick(split(rs))
        if R.random() < 0.5:
            x = xh(BAN_BE)
            who = name if who == "mình" else who
            return hoi_thoai(le_phep(f"sao {t} {who} lại {res}?", x["pa"]),
                             da(f"vì {c} nên {who} {res}.", x["pb"]))
        return cap(pick([f"{t}, vì {c} nên {who} {res}.", f"do {c}, {t} {who} {res}.",
                         f"{who} {res} {t} bởi vì {c}."]))
    if k == 1:
        c, rs = pick(COND)
        res, res2 = R.sample(split(rs), 2)
        f = pick(FUTURE)
        if R.random() < 0.5:
            x = xh(BAN_BE + NGUOI_LON)
            return hoi_thoai(le_phep(f"nếu {f} {c} thì {x['b']} định làm gì?", x["pa"]),
                             da(f"nếu {c} thì {x['c']} sẽ {res}, sau đó có thể {res2}.", x["pb"]))
        return cap(pick([f"nếu {f} {c} thì {who} sẽ {res}.", f"hễ {c} là {who} lại {res}.",
                         f"chỉ cần {f} {c} là {who} sẽ {res} rồi {res2}."]))
    if k == 2:
        c, rs = pick(CONCESS)
        res = pick(split(rs))
        return cap(pick([f"{t}, tuy {c} nhưng {who} {res}.", f"mặc dù {c}, {who} {res} trong suốt {pick(['tuần qua', 'tháng qua', 'mùa này'])}.",
                         f"dù {c} đến đâu, {who} {res}.", f"{who} {res}, cho dù {t} {c}."]))
    if k == 3:
        neg, pos = pick(NEG)
        if R.random() < 0.5:
            x = xh(BAN_BE)
            return hoi_thoai(le_phep(f"nghe nói {name} {neg}, có đúng không {x['b']}?", x["pa"]),
                             da(f"đúng đấy, {name} {neg}, {pos}.", x["pb"]))
        who = name if who == "mình" else who
        return cap(pick([f"{who} {neg}, {pos}.", f"thật ra {who} {neg}, {who} {pos}.",
                         f"{who} nói rằng mình {neg}, nhưng {pos}."]))
    ex = pick(EXCL)
    end = pick(["quá", "thật", "biết bao", "ghê", "làm sao", "quá đi mất"])
    x = xh(BAN_BE + GIA_DINH)
    return hoi_thoai(f"{pick(['ôi', 'chao ôi', 'wow', 'trời ơi', 'nhìn kìa', 'ôi chao'])}, {ex} {end}!",
                     da(pick([f"đúng thế, {ex} thật.", f"{x['c']} cũng thấy vậy đấy.",
                              f"công nhận, lâu lắm rồi {x['c']} mới thấy {ex} như thế."]), x["pb"]))


# =====================================================================
# 11. KIẾN THỨC CƠ BẢN VÀ TRỢ LÝ AI
# =====================================================================

OPPOSITE = [("cao", "thấp"), ("dài", "ngắn"), ("nóng", "lạnh"), ("nhanh", "chậm"), ("vui", "buồn"),
            ("to", "nhỏ"), ("sáng", "tối"), ("sạch", "bẩn"), ("giàu", "nghèo"), ("khỏe", "yếu"),
            ("rộng", "hẹp"), ("nặng", "nhẹ"), ("chăm chỉ", "lười biếng"), ("đông", "vắng"), ("cứng", "mềm")]
CAPITALS = [("Việt Nam", "Hà Nội"), ("Nhật Bản", "Tô-ky-ô"), ("Pháp", "Pa-ri"), ("Anh", "Luân Đôn"),
            ("Trung Quốc", "Bắc Kinh"), ("Hàn Quốc", "Xơ-un"), ("Thái Lan", "Băng Cốc"), ("Lào", "Viêng Chăn"),
            ("Campuchia", "Phnôm Pênh"), ("Nga", "Mát-xcơ-va"), ("Ý", "Rô-ma"), ("Đức", "Béc-lin")]
WEEK = split("thứ hai|thứ ba|thứ tư|thứ năm|thứ sáu|thứ bảy|chủ nhật")
UNITS = [("một giờ", "phút", 60), ("một phút", "giây", 60), ("một ngày", "giờ", 24), ("một tuần", "ngày", 7),
         ("một năm", "tháng", 12), ("một mét", "xăng-ti-mét", 100), ("một ki-lô-gam", "gam", 1000),
         ("một ki-lô-mét", "mét", 1000), ("một thế kỷ", "năm", 100)]


def g_kien_thuc():
    k = R.randrange(4)
    lead = pick(["", "bạn ơi, ", "cho mình hỏi, ", "đố bạn, ", "bạn có biết ", "mình quên mất, ", "nhờ bạn trả lời, "])
    if k == 0:
        a, b = pick(OPPOSITE)
        if R.random() < 0.5:
            a, b = b, a
        return hoi_thoai(f"{lead}từ trái nghĩa với “{a}” là gì?", f"từ trái nghĩa với “{a}” là “{b}”.")
    if k == 1:
        c, cap_ = pick(CAPITALS)
        return hoi_thoai(f"{lead}thủ đô của {c} là thành phố nào?", f"thủ đô của {c} là {cap_}.")
    if k == 2:
        i = R.randrange(7)
        after = R.random() < 0.5
        j = (i + (1 if after else -1)) % 7
        w = "sau" if after else "trước"
        return hoi_thoai(f"{lead}ngày liền {w} {WEEK[i]} là thứ mấy?", f"ngày liền {w} {WEEK[i]} là {WEEK[j]}.")
    big, small, n = pick(UNITS)
    m = R.randint(1, 9)
    big_m = so_chu(m) + big[3:]
    return hoi_thoai(f"{lead}{big_m} bằng bao nhiêu {small}?", f"{big_m} bằng {n * m} {small}.")


# (chuyện, lời động viên)
FEELINGS = [
    ("vừa bị điểm kém", "một bài kiểm tra chưa nói hết khả năng đâu, xem lại chỗ sai rồi làm lại nhé"),
    ("vừa cãi nhau với bạn thân", "khi cả hai bình tĩnh lại, thử nói chuyện thẳng thắn với nhau xem"),
    ("vừa làm mất ví", "thử nhớ lại những nơi đã qua, và nhớ khóa thẻ ngân hàng nhé"),
    ("mới bị sếp nhắc nhở", "ai cũng có lúc mắc lỗi, rút kinh nghiệm rồi sẽ tốt hơn"),
    ("đang nhớ nhà quá", "tối nay gọi về cho bố mẹ một cuộc nhé"),
    ("vừa trượt buổi phỏng vấn", "vẫn còn nhiều cơ hội khác, nghỉ một chút rồi thử tiếp nhé"),
    ("đang lo vì sắp thi", "chia nhỏ bài ra ôn và ngủ đủ giấc sẽ đỡ lo hơn nhiều"),
    ("đang bị ốm mà chỉ có một mình", "nhớ uống đủ nước và nhắn cho người thân biết nhé"),
    ("vừa làm vỡ chiếc cốc yêu thích", "đồ vật hỏng thì tiếc thật, nhưng không bị đứt tay là may rồi"),
    ("bị lỡ chuyến xe cuối", "kiểm tra xem còn cách nào về an toàn, hoặc gọi người quen đến đón nhé"),
    ("làm mãi một việc mà chưa xong", "chia nó thành từng bước nhỏ rồi làm từng bước một xem"),
    ("thấy dạo này học không vào", "thử học từng quãng ngắn và nghỉ giữa giờ xem sao"),
    ("mới chuyển đến nơi ở mới nên chưa quen ai", "thử tham gia một câu lạc bộ gần nhà, sẽ dễ có bạn hơn"),
    ("bị mưa ướt hết người", "về thay quần áo khô và uống gì đó ấm nhé"),
]


ASSIST = [
    (["bạn là ai?", "bạn tên gì?", "giới thiệu về bản thân đi.", "bạn là người hay máy?"],
     ["mình là trợ lý AI nói tiếng Việt, mình được tạo ra để trò chuyện và hỗ trợ bạn.",
      "mình là một mô hình AI chứ không phải người thật. mình có thể trò chuyện bằng tiếng Việt."]),
    (["bạn làm được những gì?", "bạn giúp mình được việc gì?"],
     ["mình có thể trò chuyện, trả lời câu hỏi đơn giản và giúp bạn luyện tiếng Việt."]),
    (["bạn có biết thời tiết ngoài trời lúc này không?", "bây giờ ngoài đường có mưa không bạn?",
      "giá vàng hôm nay là bao nhiêu?", "đội nào vừa thắng trận tối qua?"],
     ["mình không xem được thông tin trực tiếp nên không biết chắc. bạn nên tra ở nguồn mới nhất nhé.",
      "cái này mình không cập nhật được. bạn xem báo hoặc ứng dụng chuyên dụng sẽ chính xác hơn."]),
    (["cảm ơn bạn nhiều nhé.", "bạn giúp mình nhiều quá.", "cảm ơn nha."],
     ["không có gì, giúp được bạn là mình vui rồi.", "rất sẵn lòng, cần gì bạn cứ hỏi tiếp nhé."]),
    (["bạn trả lời sai rồi.", "câu vừa rồi không đúng đâu."],
     ["xin lỗi bạn, bạn chỉ giúp mình chỗ sai để mình trả lời lại nhé.",
      "cảm ơn bạn đã nhắc. bạn nói rõ hơn để mình sửa nhé."]),
]


def g_tro_ly():
    if R.random() < 0.8:
        x = xh(BAN_BE)
        story, comfort = pick(FEELINGS)
        a, b = x["a"], x["b"]
        t = pick(["hôm nay", "dạo này", "mấy hôm nay", "từ sáng đến giờ", "tối nay"])
        opener = pick([f"{a} buồn quá, {a} {story}.", f"{t} {a} không vui, {a} {story}.",
                       f"{b} ơi, {a} {story}.", f"nghe {a} kể này, {a} {story}.",
                       f"{a} {story}, chán quá.", f"{b} có rảnh không, {a} {story}.",
                       f"chẳng biết kể với ai, {a} {story}."])
        return hoi_thoai(
            le_phep(opener, x["pa"]),
            da(pick([f"{x['c']} hiểu cảm giác đó.", f"nghe mà thương {x['d']} quá.", f"{x['d']} đừng buồn quá.",
                     f"cảm ơn {x['d']} đã kể cho {x['c']} nghe."]) + f" {comfort}.", x["pb"]),
            le_phep(pick([f"cảm ơn {b}, {a} thấy đỡ hơn rồi.", f"ừ, {a} sẽ thử xem." if not x["pa"] else f"vâng, {a} sẽ thử xem.",
                          f"có {b} nghe {a} nói là vui rồi.", f"nói ra được, {a} thấy nhẹ lòng hơn."]), x["pa"]),
        )
    qs, ans = pick(ASSIST)
    # lời mở đầu chỉ hợp với câu hỏi về bản thân trợ lý
    pre = pick(["", "này, ", "à, ", "chào bạn, ", "cho mình hỏi, "]) if qs[0].startswith("bạn") and "sai" not in qs[0] else ""
    return hoi_thoai(pre + pick(qs), pick(ans))


# =====================================================================
# 11.5. CÀ PHÊ
# =====================================================================

CAPHE_DRINKS = split(
    "cà phê đen|cà phê sữa|cà phê phin|cà phê đá|cà phê nóng|cà phê bạc xỉu|"
    "cà phê cốt đầu|cà phê hòa tan|cà phê truyền thống|cà phê ripe|"
    "cà phê sữa đá|cà phê đen đá|cà phê sữa nóng|cà phê đen nóng"
)
CAPHE_QUAN = split(
    "quán cà phê|cà phê hồ|cà phê đường phố|cà phê 현재|cà phê hiện đại|"
    "quán cà phê nhỏ|cà phê classic|cà phê vintage|cà phê landing|cà phê glass"
)
CAPHE_ACTION = split(
    "phê cà phê|uống cà phê|phê pha|cā phê|chén cà phê|ly cà phê|"
    "ly cà phê sữa|ly cà phê đen|ly cà phê đá"
)


def g_ca_phe():
    k = R.randrange(6)
    x = xh(BAN_BE + NGUOI_LON)
    t = pick(FUTURE)
    if k == 0:  # uống cà phê hằng ngày
        drink = pick(CAPHE_DRINKS)
        when = pick(["sáng sớm", "buổi sáng", "tối nay", "chiều nay", "khi rảnh", "sau công việc"])
        return hoi_thoai(
            le_phep(f"{x['b']} uống {drink} khi nào?", x["pa"]),
            da(f"{x['c']} thường uống {drink} vào {when}.", x["pb"]),
            le_phep(f"{x['a']} cũng thích uống {drink} không?", x["pa"]),
            da(f"{x['c']} thích rất nhiều, {pick(['hạn dùng', 'ngon', 'đậm đà', 'thơm'])}.", x["pb"]),
        )
    if k == 1:  # gặp bạn ở quán cà phê
        quan = pick(CAPHE_QUAN)
        action = pick(CAPHE_ACTION)
        return hoi_thoai(
            le_phep(f"{t} {x['b']} có muốn {action} tại {quan} không?", x["pa"]),
            da(f"{x['c']} đồng ý, {pick(['rất tốt', 'hay quá', 'được chứ'])}.", x["pb"]),
            le_phep(f"{x['a']} sẽ qua đón {x['b']} lúc {pick(['sáng sớm', 'chiều nay', 'tối nay'])}.", x["pa"]),
            da(f"được, {x['d']} chờ {x['c']} nhé.", x["pb"]),
        )
    if k == 2:  # phê pha cà phê
        drink = pick(CAPHE_DRINKS)
        note = pick(["không đường", "ít đường", "nhiều đường", "ít sữa", "nhiều sữa", "đá vừa", "đá nhiều"])
        return hoi_thoai(
            f"{x['a']} cho {x['b']} một ly {drink} {note}.",
            f"dạ vâng, {x['c']} đang phê cho {x['d']}.",
            f"{x['a']} cảm ơn {x['b']} nhiều.",
            f"dạ vâng, {x['c']} mời {x['d']}.",
        )
    if k == 3:  # so sánh cà phê
        d1, d2 = R.sample(CAPHE_DRINKS, 2)
        return hoi_thoai(
            f"{x['a']} hỏi {x['b']}: {d1} hay {d2} ngon hơn?",
            f"{x['c']} thích {d1} hơn vì nó {pick(['đậm đà', 'thơm', 'nhẹ nhàng', 'mềm'])}.",
            f"{x['a']} thấy {d2} cũng {pick(['đáng uống', 'ngon', 'không tệ'])}.",
            f"{x['c']} dặn {x['d']} thử lần sau xem sao.",
        )
    if k == 4:  # cà phê sáng
        drink = pick(CAPHE_DRINKS)
        return hoi_thoai(
            le_phep(f"{x['b']} có quen uống {drink} sáng không?", x["pa"]),
            da(f"{x['c']} quen, uống xong thì {pick(['t tỉnh', 'thơm ngon', 'đau đầu bớt', 'tỏ ra'])}.", x["pb"]),
            le_phep(f"{x['a']} cũng nên thử uống {drink} sáng xem sao.", x["pa"]),
            da(f"được, {x['d']} sẽ thử vào mai sáng.", x["pb"]),
        )
    # uống cà phê cùng bạn
    quan = pick(CAPHE_QUAN)
    return hoi_thoai(
        le_phep(f"{t} {x['b']} đến {quan} phê một chút không?", x["pa"]),
        da(f"{x['c']} đồng ý, {pick(['đúng lúc cần', 'đúng lúc cần nghỉ ngơi', 'hôm nay mệt quá'])}.", x["pb"]),
        le_phep(f"{x['a']} chọn {pick(CAPHE_DRINKS)} nhé.", x["pa"]),
        da(f"{x['c']} cũng chọn {pick(CAPHE_DRINKS)} như {x['d']}.", x["pb"]),
    )


# =====================================================================
# 12. BỘ ĐIỀU PHỐI
# =====================================================================

# (tên nhóm, hàm sinh, tỉ trọng khi chọn)
CATEGORIES = [
    ("chao_hoi", g_chao_hoi, 11), ("doi_thuong", g_doi_thuong, 17), ("mo_ta", g_mo_ta, 11),
    ("tinh_huong", g_tinh_huong, 15), ("tre_em", g_tre_em, 10), ("slang", g_slang, 9),
    ("chinh_ta", g_chinh_ta, 8), ("cau_phuc", g_cau_phuc, 13), ("kien_thuc", g_kien_thuc, 2),
    ("tro_ly", g_tro_ly, 4), ("ca_phe", g_ca_phe, 6),
]
_NAMES = [c[0] for c in CATEGORIES]
_FUNCS = {c[0]: c[1] for c in CATEGORIES}
_WEIGHTS = [c[2] for c in CATEGORIES]


def _sample():
    name = R.choices(_NAMES, weights=_WEIGHTS)[0]
    return name, unicodedata.normalize("NFC", _FUNCS[name]())


def _make_chunk(task):
    """Sinh một lô. Mỗi lô có seed riêng nên chạy song song vẫn tái lập được."""
    seed, idx, size = task
    R.seed(seed * 1_000_003 + idx)
    return [_sample() for _ in range(size)]


def _digest(line):
    return int.from_bytes(hashlib.blake2b(line.encode("utf-8"), digest_size=8).digest(), "big")


def generate_corpus(num_samples=DEFAULT_NUM_SAMPLES, output_path=CORPUS_PATH,
                    seed=42, workers=None, verbose=True,
                    num_single=None, num_dialogues=None):
    """Sinh num_samples dòng KHÔNG TRÙNG NHAU và ghi vào output_path.

    num_single / num_dialogues chỉ để code cũ gọi vẫn chạy: tổng số dòng là
    tổng hai số này, còn tỉ lệ câu đơn / hội thoại theo CATEGORIES.
    """
    if num_single is not None or num_dialogues is not None:
        num_samples = (num_single or 0) + (num_dialogues or 0)
    output_path = os.fspath(output_path)
    out_dir = os.path.dirname(output_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    workers = workers or os.cpu_count() or 1
    start = time.time()

    tmp = tempfile.mkdtemp(prefix="corpus_", dir=out_dir)
    pool = mp.Pool(workers) if workers > 1 else None
    seen, stats, written, chunk_id, next_report = set(), Counter(), 0, 0, 100_000
    shuffler = random.Random(seed)
    try:
        buckets = [open(os.path.join(tmp, f"{i}.txt"), "w", encoding="utf-8") for i in range(NUM_BUCKETS)]
        try:
            while written < num_samples:
                # Sinh theo từng đợt nhỏ để RAM không phình ra
                size = min(CHUNK_SIZE, max(500, (num_samples - written) // CHUNKS_PER_ROUND))
                tasks = [(seed, chunk_id + i, size) for i in range(CHUNKS_PER_ROUND)]
                chunk_id += CHUNKS_PER_ROUND
                results = pool.map(_make_chunk, tasks) if pool else map(_make_chunk, tasks)
                before = written
                for chunk in results:
                    for name, line in chunk:
                        if written >= num_samples:
                            break
                        h = _digest(line)
                        if h in seen:
                            continue
                        seen.add(h)
                        buckets[shuffler.randrange(NUM_BUCKETS)].write(line + "\n")
                        stats[name] += 1
                        written += 1
                if written - before < size * CHUNKS_PER_ROUND * 0.02 and written < num_samples:
                    print(f"Cảnh báo: gần hết mẫu mới, dừng ở {written:,} dòng.")
                    break
                if verbose and written >= next_report:
                    print(f"  {written:,} dòng ({time.time() - start:.0f} giây)")
                    next_report += 100_000
        finally:
            for f in buckets:
                f.close()

        # Xáo trộn từng ngăn rồi nối lại, mỗi lần chỉ giữ một ngăn trong RAM
        part = output_path + ".tmp"
        with open(part, "w", encoding="utf-8") as out:
            for i in range(NUM_BUCKETS):
                with open(os.path.join(tmp, f"{i}.txt"), encoding="utf-8") as f:
                    lines = f.readlines()
                shuffler.shuffle(lines)
                out.writelines(lines)
        os.replace(part, output_path)
    finally:
        if pool:
            pool.close()
            pool.join()
        shutil.rmtree(tmp, ignore_errors=True)

    if verbose:
        mb = os.path.getsize(output_path) / 1e6
        print(f"Xong: {written:,} dòng, {mb:.1f} MB, {time.time() - start:.0f} giây -> {output_path}")
        for name in _NAMES:
            print(f"  {name:<11} {stats[name]:>9,}  ({stats[name] / max(written, 1):.1%})")
    return output_path


# ---------- Hai hàm cũ, giữ lại để code khác vẫn import được ----------

def _collect(num, want_dialogue):
    out = []
    while len(out) < num:
        line = _sample()[1]
        if line.startswith("A: ") == want_dialogue:
            out.append(line)
    return out


def generate_single_sentences(num_sentences):
    return _collect(num_sentences, False)


def generate_dialogues(num_dialogues):
    return _collect(num_dialogues, True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sinh corpus tiếng Việt tổng hợp")
    ap.add_argument("-n", "--num", type=int, default=DEFAULT_NUM_SAMPLES, help="số dòng")
    ap.add_argument("-o", "--output", default=CORPUS_PATH, help="file đầu ra")
    ap.add_argument("-w", "--workers", type=int, default=None, help="số tiến trình")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate_corpus(args.num, args.output, seed=args.seed, workers=args.workers)