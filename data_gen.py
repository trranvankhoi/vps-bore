"""
Sinh dữ liệu văn bản & hội thoại tiếng Việt tổng hợp (từ đầu, không LaTeX)
Phiên bản nâng cấp: Chuẩn ngữ pháp, hợp ngữ nghĩa, đa dạng cấu trúc (10.000 dòng).
Dùng để tạo corpus ban đầu cho việc train mô hình ngôn ngữ.
"""

import os
import random
from config import DATA_DIR, CORPUS_PATH

random.seed(42)

# ==================== 1. TỪ VỰNG PHÂN LOẠI THEO NGỮ NGHĨA ====================

HUMAN_SUBJECTS = [
    "tôi", "mình", "bạn", "anh ấy", "cô ấy", "anh", "chị", "chúng ta",
    "chúng mình", "mọi người", "họ", "cô giáo", "thầy giáo", "bạn học",
    "người bạn", "sinh viên", "học sinh", "bác sĩ", "kỹ sư", "em trai", "chị gái"
]

ANIMAL_SUBJECTS = [
    "con mèo", "con chó", "chú mèo nhỏ", "chú cún", "con chim"
]

# Nhóm (động từ, tân ngữ tương thích) để tránh ghép câu vô nghĩa
ACTION_PAIRS = [
    (["ăn", "nấu", "chuẩn bị", "mua", "thích"], [
        "cơm", "phở", "bánh mì", "bún chả", "một bát cơm", "một đĩa trái cây", "bữa sáng", "bữa tối"
    ]),
    (["uống", "pha", "mua", "gọi"], [
        "nước lọc", "một cốc nước", "cà phê", "trà đá", "trà sữa", "nước cam", "sữa tươi"
    ]),
    (["đọc", "mượn", "tìm", "mua", "xem"], [
        "một cuốn sách", "sách giáo khoa", "tài liệu", "báo buổi sáng", "truyện ngắn", "bài viết"
    ]),
    (["viết", "hoàn thành", "kiểm tra", "sửa"], [
        "bài tập", "báo cáo", "ghi chú", "một lá thư", "đoạn văn", "kế hoạch"
    ]),
    (["sử dụng", "dùng", "mua", "mang theo", "sửa"], [
        "điện thoại", "máy tính", "laptop", "một chiếc bút", "tai nghe", "chiếc đồng hồ"
    ]),
    (["mặc", "giặt", "mua", "chọn"], [
        "chiếc áo mới", "một cái áo khoác", "một cái mũ", "đôi giày thể thao"
    ]),
    (["nghe", "bật", "tìm"], [
        "nhạc nhẹ", "một bài hát hay", "tin tức", "podcast tiếng Việt"
    ]),
    (["xem", "theo dõi"], [
        "phim", "chương trình thời sự", "trận bóng đá", "video học tập"
    ]),
]

# Nội động từ (không cần tân ngữ đồ vật)
INTRANSITIVE_VERBS = [
    "ngủ", "nghỉ ngơi", "đi dạo", "chạy bộ", "làm việc", "học bài",
    "tập thể dục", "suy nghĩ", "trò chuyện", "cười nói", "thư giãn"
]

ANIMAL_ACTIONS = [
    "ngủ", "chạy nhảy", "nằm sưởi nắng", "chơi đùa", "uống nước", "ăn cơm"
]

# Tính từ chia theo đối tượng
HUMAN_ADJECTIVES = [
    "vui vẻ", "thân thiện", "chăm chỉ", "tốt bụng", "hòa đồng",
    "nhiệt tình", "lạc quan", "cẩn thận", "thông minh", "bình tĩnh"
]

HUMAN_STATES = [
    "khỏe", "vui", "hơi mệt", "hào hứng", "thoải mái",
    "bình thường", "tích cực", "hạnh phúc", "thư thái", "bận rộn"
]

WEATHER_STATES = [
    "đẹp", "mát mẻ", "nắng ấm", "hơi lạnh", "se lạnh",
    "trong xanh", "dễ chịu", "có mưa nhẹ", "nóng bức", "nhiều mây"
]

FOOD_ADJECTIVES = [
    "rất ngon", "thơm ngon", "đậm đà", "tươi ngon", "hơi nhạt", "nóng hổi", "dễ ăn"
]

TENSES = ["", "đang", "đã", "vừa mới", "sẽ", "sắp"]

PLACES = [
    "ở nhà", "trong phòng", "ở trường", "tại công ty", "trong công viên",
    "tại quán cà phê", "ở thư viện", "trong bếp", "trên sân thượng",
    "ngoài phố", "tại siêu thị", "ở hiệu sách", "dưới gốc cây"
]

ANIMAL_PLACES = [
    "trên ghế sofa", "dưới gầm bàn", "trong sân", "ngoài vườn", "trên thảm", "ở góc phòng"
]

TIMES = [
    "hôm nay", "hôm qua", "sáng nay", "chiều nay", "tối nay",
    "vào buổi sáng", "vào buổi chiều", "vào buổi tối",
    "cuối tuần này", "tuần trước", "ngày mai", "lúc nãy"
]

FUTURE_TIMES = [
    "ngày mai", "tối nay", "chiều nay", "cuối tuần này", "tuần tới", "vào buổi tối"
]

GREETINGS = [
    "chào bạn", "xin chào", "chào buổi sáng", "chào buổi chiều",
    "chào buổi tối", "chào anh", "chào chị", "chào mọi người", "chào cả nhà"
]

CLOSINGS = [
    "tạm biệt", "hẹn gặp lại", "chúc bạn một ngày tốt lành",
    "chúc bạn ngủ ngon", "chúc bạn luôn vui vẻ", "hẹn gặp lại sau nhé",
    "chúc bạn làm việc hiệu quả", "chúc bạn cuối tuần vui vẻ"
]

NAMES = ["An", "Bình", "Hà", "Nam", "Lan", "Minh", "Hương", "Dũng", "Mai", "Tuấn", "Linh", "Khoa"]
JOBS = ["giáo viên", "bác sĩ", "kỹ sư phần mềm", "lập trình viên", "nhân viên văn phòng", "sinh viên", "kế toán", "thiết kế đồ họa"]
COLORS = ["đỏ", "xanh dương", "xanh lá", "vàng", "trắng", "đen", "tím", "hồng", "xám", "cam"]
CITIES = ["Hà Nội", "Thành phố Hồ Chí Minh", "Đà Nẵng", "Hải Phòng", "Cần Thơ", "Huế", "Đà Lạt"]

# ==================== 2. HÀM TIỆN ÍCH ====================

def _cap(text: str) -> str:
    """Viết hoa chữ cái đầu câu và chuẩn hóa khoảng trắng."""
    text = " ".join(text.split())
    if not text:
        return text
    return text[0].upper() + text[1:]


def _random_action():
    verbs, objs = random.choice(ACTION_PAIRS)
    return random.choice(verbs), random.choice(objs)


def _format_tense_verb(tense: str, verb: str) -> str:
    return f"{tense} {verb}".strip() if tense else verb


# ==================== 3. SINH CÂU ĐƠN & CÂU GHÉP ====================

def _gen_single_sentence() -> str:
    mode = random.choices(
        ["action_obj", "intransitive", "state_desc", "weather_food", "animal", "compound", "qa_single", "greeting_closing"],
        weights=[26, 15, 13, 10, 8, 16, 7, 5],
        k=1
    )[0]

    s1 = random.choice(HUMAN_SUBJECTS)
    s2 = random.choice([x for x in HUMAN_SUBJECTS if x != s1])
    tense = random.choice(TENSES)
    place = random.choice(PLACES)
    time = random.choice(TIMES)

    if mode == "action_obj":
        v, obj = _random_action()
        tv = _format_tense_verb(tense, v)
        tpl = random.choice([
            f"{s1} {tv} {obj}.",
            f"{s1} {tv} {obj} {place}.",
            f"{time}, {s1} {tv} {obj} {place}.",
            f"{s1} không {v} {obj} {time}.",
            f"{s1} chưa {v} {obj}.",
            f"{s1} muốn {v} {obj} {place}.",
            f"{s1} cần {v} {obj} vào {random.choice(['buổi sáng', 'buổi chiều', 'buổi tối'])}.",
        ])
        return _cap(tpl)

    if mode == "intransitive":
        v = random.choice(INTRANSITIVE_VERBS)
        tv = _format_tense_verb(tense, v)
        tpl = random.choice([
            f"{s1} {tv} {place}.",
            f"{time}, {s1} {tv}.",
            f"{s1} {tv} {place} {time}.",
            f"{s1} thường {v} {place} vào cuối tuần.",
            f"{s1} không thích {v} một mình.",
        ])
        return _cap(tpl)

    if mode == "state_desc":
        adj = random.choice(HUMAN_ADJECTIVES)
        state = random.choice(HUMAN_STATES)
        tpl = random.choice([
            f"{s1} là người rất {adj}.",
            f"{s1} cảm thấy {state} {time}.",
            f"{time}, {s1} thấy khá {state}.",
            f"{s1} luôn {adj} khi làm việc cùng {s2}.",
            f"{s1} không hề thấy mệt {time}.",
        ])
        return _cap(tpl)

    if mode == "weather_food":
        w = random.choice(WEATHER_STATES)
        food = random.choice(ACTION_PAIRS[0][1])
        f_adj = random.choice(FOOD_ADJECTIVES)
        tpl = random.choice([
            f"Thời tiết {time} thật {w}.",
            f"Hôm nay trời {w}, rất thích hợp để đi dạo.",
            f"Ở {random.choice(CITIES)}, thời tiết {time} khá {w}.",
            f"Món {food} ở quán này {f_adj}.",
            f"{s1} khen {food} {time} {f_adj}.",
        ])
        return _cap(tpl)

    if mode == "animal":
        ani = random.choice(ANIMAL_SUBJECTS)
        av = random.choice(ANIMAL_ACTIONS)
        ap = random.choice(ANIMAL_PLACES)
        tpl = random.choice([
            f"{ani} đang {av} {ap}.",
            f"{time}, {ani} thích {av} {ap}.",
            f"{s1} đang chăm sóc {ani} {place}.",
        ])
        return _cap(tpl)

    if mode == "compound":
        v1, obj1 = _random_action()
        v2, obj2 = _random_action()
        v_intr = random.choice(INTRANSITIVE_VERBS)
        state = random.choice(HUMAN_STATES)
        w = random.choice(WEATHER_STATES)
        tpl = random.choice([
            f"{s1} đang {v1} {obj1}, còn {s2} thì đang {v2} {obj2}.",
            f"Sau khi {v1} {obj1}, {s1} sẽ {v_intr} {place}.",
            f"Vì {time} trời {w} nên {s1} quyết định ở nhà {v1} {obj1}.",
            f"Nếu rảnh {random.choice(FUTURE_TIMES)}, {s1} sẽ cùng {s2} {v2} {obj2}.",
            f"Tuy hơi bận nhưng {s1} vẫn tranh thủ {v1} {obj1}.",
            f"Khi {s1} đang {v_intr} {place} thì {s2} gọi điện hỏi thăm.",
        ])
        return _cap(tpl)

    if mode == "qa_single":
        v, obj = _random_action()
        tpl = random.choice([
            f"Bạn đang {v} gì thế? Tôi đang {v} {obj}.",
            f"Bạn đã {v} {obj} chưa? Tôi vừa mới {v} xong.",
            f"Thời tiết hôm nay thế nào? Trời hôm nay rất {random.choice(WEATHER_STATES)}.",
            f"Bạn sống ở đâu? Tôi đang sống và làm việc tại {random.choice(CITIES)}.",
        ])
        return _cap(tpl)

    # greeting_closing
    g = random.choice(GREETINGS)
    c = random.choice(CLOSINGS)
    tpl = random.choice([
        f"{g}, chúc bạn một ngày làm việc thật {random.choice(['hiệu quả', 'nhiều niềm vui', 'thuận lợi'])}!",
        f"{g}! Hôm nay bạn có kế hoạch gì chưa?",
        f"Mình phải đi bây giờ, {c} nhé!",
        f"{c}!",
    ])
    return _cap(tpl)


# ==================== 4. SINH HỘI THOẠI (2 - 4 LƯỢT) ====================

def _gen_dialogue() -> str:
    topic = random.choice([
        "greeting_health", "intro_name_job", "current_activity",
        "food_drink", "weather_plan", "hobby_color",
        "pet", "ai_assistant", "closing"
    ])

    g1, g2 = random.sample(GREETINGS, 2)
    name = random.choice(NAMES)
    job = random.choice(JOBS)
    city = random.choice(CITIES)
    state = random.choice(HUMAN_STATES)
    color = random.choice(COLORS)
    weather = random.choice(WEATHER_STATES)
    place = random.choice(PLACES)
    ftime = random.choice(FUTURE_TIMES)
    closing = random.choice(CLOSINGS)

    if topic == "greeting_health":
        turns = random.choice([
            [
                f"A: {_cap(g1)}, dạo này bạn khỏe không?",
                f"B: {_cap(g2)}! Mình {state}, cảm ơn bạn. Còn bạn thế nào?",
                f"A: Mình cũng rất {random.choice(['khỏe', 'ổn', 'vui'])}, công việc dạo này khá thuận lợi."
            ],
            [
                f"A: {_cap(g1)}, hôm nay bạn thấy trong người thế nào?",
                f"B: Hôm nay mình cảm thấy {state}. Hy vọng bạn cũng có một ngày tốt lành."
            ]
        ])

    elif topic == "intro_name_job":
        turns = random.choice([
            [
                "A: Xin lỗi, bạn tên là gì nhỉ?",
                f"B: Mình tên là {name}. Rất vui được làm quen với bạn.",
                f"A: Chào {name}, bạn hiện đang làm nghề gì?",
                f"B: Mình đang là {job} tại {city}."
            ],
            [
                "A: Bạn quê ở đâu vậy?",
                f"B: Mình từ {city}, hiện đang học tập và làm việc ở đây."
            ]
        ])

    elif topic == "current_activity":
        v, obj = _random_action()
        v2, obj2 = _random_action()
        turns = random.choice([
            [
                "A: Bạn đang làm gì đấy?",
                f"B: Mình đang {v} {obj} {place}. Còn bạn thì sao?",
                f"A: Mình vừa mới {v2} {obj2} xong, giờ chuẩn bị nghỉ ngơi một chút."
            ],
            [
                f"A: {ftime.capitalize()} bạn có dự định đi đâu không?",
                f"B: Mình định đi {place} để {v} {obj}."
            ]
        ])

    elif topic == "food_drink":
        food = random.choice(ACTION_PAIRS[0][1])
        drink = random.choice(ACTION_PAIRS[1][1])
        turns = random.choice([
            [
                "A: Trưa nay bạn đã ăn cơm chưa?",
                f"B: Mình ăn rồi, hôm nay mình ăn {food}.",
                f"A: Nghe ngon quá! Chiều nay mình mời bạn đi uống {drink} nhé.",
                "B: Tuyệt vời, hẹn bạn lúc 4 giờ chiều."
            ],
            [
                "A: Bạn thích uống gì nhất?",
                f"B: Mình thích uống {drink}, nhất là vào những ngày trời {weather}."
            ]
        ])

    elif topic == "weather_plan":
        turns = [
            f"A: Thời tiết hôm nay thế nào hả bạn?",
            f"B: Hôm nay trời {weather} lắm, rất thích hợp để ra ngoài đi dạo.",
            f"A: Vậy {ftime} chúng mình cùng đi công viên nhé!",
            "B: Đồng ý luôn!"
        ]

    elif topic == "hobby_color":
        v, obj = random.choice(ACTION_PAIRS[2][0]), random.choice(ACTION_PAIRS[2][1])
        turns = random.choice([
            [
                "A: Lúc rảnh rỗi bạn thường thích làm gì?",
                f"B: Mình thích {v} {obj} và nghe nhạc nhẹ.",
                "A: Sở thích của bạn thật thư giãn."
            ],
            [
                "A: Bạn thích màu gì nhất?",
                f"B: Mình thích màu {color} vì nhìn rất dễ chịu."
            ]
        ])

    elif topic == "pet":
        ani = random.choice(ANIMAL_SUBJECTS)
        av = random.choice(ANIMAL_ACTIONS)
        ap = random.choice(ANIMAL_PLACES)
        turns = [
            "A: Nhà bạn có nuôi thú cưng không?",
            f"B: Có chứ, mình nuôi một {ani} rất dễ thương.",
            f"A: Nó đang làm gì thế?",
            f"B: Nó đang {av} {ap} kia kìa."
        ]

    elif topic == "ai_assistant":
        turns = random.choice([
            [
                "A: Bạn là ai vậy?",
                "B: Mình là trợ lý AI tiếng Việt. Mình có thể trò chuyện và hỗ trợ bạn.",
                "A: Bạn giúp mình tóm tắt đoạn văn này được không?",
                "B: Được chứ, bạn hãy gửi nội dung cho mình nhé."
            ],
            [
                "A: Hôm nay bạn học được gì mới chưa?",
                "B: Mình đang luyện tập đọc hiểu và viết câu tiếng Việt tự nhiên hơn mỗi ngày."
            ]
        ])

    else:  # closing
        turns = [
            "A: Muộn rồi, mình phải về đây.",
            f"B: Ừ, bạn đi đường cẩn thận nhé. {_cap(closing)}!",
            "A: Cảm ơn bạn, hẹn gặp lại sau!"
        ]

    return " ".join(turns)


# ==================== 5. HÀM SINH CHÍNH (GIỮ NGUYÊN INTERFACE) ====================

def generate_single_sentences(num_sentences, allow_duplicates=False):
    """Sinh câu đơn tiếng Việt."""
    if allow_duplicates:
        return [_gen_single_sentence() for _ in range(num_sentences)]

    sentences = []
    seen = set()
    max_attempts = num_sentences * 10
    attempts = 0

    while len(sentences) < num_sentences and attempts < max_attempts:
        attempts += 1
        s = _gen_single_sentence()
        if s not in seen:
            seen.add(s)
            sentences.append(s)

    # Nếu không gian mẫu chưa đủ lớn để tránh trùng 100%, bổ sung phần còn thiếu
    while len(sentences) < num_sentences:
        sentences.append(_gen_single_sentence())

    return sentences


def generate_dialogues(num_dialogues, allow_duplicates=False):
    """Sinh hội thoại tiếng Việt (2 - 4 lượt: A: ... B: ...)."""
    if allow_duplicates:
        return [_gen_dialogue() for _ in range(num_dialogues)]

    dialogues = []
    seen = set()
    max_attempts = num_dialogues * 10
    attempts = 0

    while len(dialogues) < num_dialogues and attempts < max_attempts:
        attempts += 1
        d = _gen_dialogue()
        if d not in seen:
            seen.add(d)
            dialogues.append(d)

    while len(dialogues) < num_dialogues:
        dialogues.append(_gen_dialogue())

    return dialogues


def generate_corpus(num_single=8000, num_dialogues=2000, output_path=CORPUS_PATH):
    """Sinh corpus tiếng Việt (mặc định 10.000 dòng) và lưu vào file."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"Đang sinh {num_single} câu đơn...")
    single_sentences = generate_single_sentences(num_single)

    print(f"Đang sinh {num_dialogues} cuộc hội thoại...")
    dialogues = generate_dialogues(num_dialogues)

    all_lines = single_sentences + dialogues
    random.shuffle(all_lines)

    with open(output_path, "w", encoding="utf-8") as f:
        for i, line in enumerate(all_lines):
            f.write(line + "\n")
            if (i + 1) % 2000 == 0:
                print(f"  Đã ghi {i + 1} dòng...")

    total = len(all_lines)
    print(f"Hoàn thành. Tổng {total} dòng lưu tại: {output_path}")
    return output_path


if __name__ == "__main__":
    # Tổng đúng 10.000 câu/dòng (8.000 câu đơn + 2.000 hội thoại)
    generate_corpus(num_single=8000, num_dialogues=2000)
