"""
Sinh dữ liệu văn bản & hội thoại tiếng Việt tổng hợp (từ đầu, không LaTeX)
Dùng để tạo corpus ban đầu cho việc train mô hình ngôn ngữ.
"""

import random
import os
from config import DATA_DIR, CORPUS_PATH

random.seed(42)

# ==================== TỪ VỰNG CƠ BẢN TIẾNG VIỆT ====================
SUBJECTS = [
    "tôi", "bạn", "hắn", "cô ấy", "anh", "chị", "chúng ta", "chúng mình",
    "mọi người", "bọn họ", "con mèo", "con chó", "cô giáo", "thầy giáo",
    "bạn học", "người bạn", "người lạ", "người yêu", "vợ", "chồng",
    "bé", "ông bà", "người lớn", "trẻ em", "sinh viên", "giáo viên"
]

VERBS = [
    "là", "đang làm", "đang nói", "đang đọc", "đang viết", "đang ăn",
    "đang uống", "đang ngủ", "đang đi", "đang đến", "đang xem", "đang nghe",
    "thấy", "nghe", "nói", "hỏi", "trả lời", "chú ý", "biết", "nhớ", "quên",
    "yêu", "thích", "ghét", "muốn", "cần", "đến", "về", "ở", "làm", "chơi"
]

OBJECTS = [
    "một cuốn sách", "một chiếc bút", "một cái ghế", "một cái bàn",
    "một chiếc xe", "một con mèo", "một con chó", "một cái cừa",
    "một con chim", "một cái bóng", "một chiếc đồng hồ", "một cái tủ lạnh",
    "một chiếc điện thoại", "một cái máy tính", "một cái tủ", "một cái giường",
    "một cốc nước", "một bát cơm", "một đĩa cơm", "một chiếc áo", "một cái mũ"
]

ADJECTIVES = [
    "đẹp", "xấu", "lớn", "nhỏ", "mau", "chậm", "mới", "cũ", "tốt",
    "rẻ", "đắt", "cao", "thấp", "nóng", "lạnh", "mát", "mềm", "cứng",
    "mượt", "đèn", "tươi", "ngon", "không ngon", "fragrant", "hương"
]

PLACES = [
    "trong phòng", "trên bàn", "dưới giường", "vào cửa", "ra cửa",
    "trên phố", "trong trường", "ở nhà", "ở công ty", "trong công viên",
    "trên sân thượng", "dưới gốc cây", "trong bếp", "trên mặt đất",
    "tại quán cà phê", "tại thư viện", "tại bệnh viện", "tại chợ"
]

TIMES = [
    "hôm nay", "hôm qua", "ngày mai", "buổi sáng", "buổi chiều",
    "buổi tối", "lúc nọ", "lúc này", "khi nào", "vừa rồi",
    "ngày khác", "tuần này", "tháng này", "năm nay"
]

CONJUNCTIONS = [
    "và", "hoặc", "nhưng", "do đó", "vì", "khi", "nếu", "thì", "mà",
    "cũng", "lại", "rồi", "đầu tiên", "sau đó", "cuối cùng"
]

GREETINGS = [
    "chào bạn", "chào buổi sáng", "chào buổi chiều", "chào buổi tối",
    "chào anh", "chào chị", "chào mọi người", "chào bạn bè",
    "chào cô giáo", "chào thầy giáo", "chào cả nhà", "chào mọi người ơi"
]

FEELINGS = [
    "khỏe", "không khỏe", "vui", "buồn", "mệt", "hứng thú", "bình thường",
    "tích cực", "tiêu cực", "vui vẻ", "hạnh phúc", "độn", "lo lắng", "sợ hãi"
]

QUESTIONS = [
    "bạn tên là gì?", "bạn đang làm gì?", "bạn ở đâu?", "bạn từ đâu?",
    "bạn thích gì?", "bạn đang đọc sách gì?", "bạn đã ăn chưa?",
    "thời tiết hôm nay thế nào?", "bạn có sức khỏe không?", "bạn thích màu gì?",
    "bạn bao giờ ngủ?", "bạn có con gì không?", "bạn thích món ăn gì?",
    "bạn đang đi đâu?", "bạn đang đi về đâu?"
]

ANSWERS = [
    "tên tôi là AI", "tôi đang học tập", "tôi ở Việt Nam",
    "tôi từ Việt Nam", "tôi thích đọc sách", "tôi đã ăn rồi",
    "thời tiết hôm nay đẹp", "tôi có sức khỏe tốt", "tôi thích màu xanh",
    "tôi ngủ vào đêm", "tôi không có con gì", "tôi thích cơm",
    "tôi đang đi công ty", "tôi đang về nhà"
]

CLOSINGS = [
    "tạm biệt", "hẹn gặp lại", "chúc bạn một ngày tốt lành",
    "chúc bạn ngủ ngon", "chúc bạn vui vẻ", "bye", "hẹn sau",
    "chúc bạn thành công", "chúc bạn an khang"
]

# ==================== TEMPLATE CÂU ĐƠN ====================
SINGLE_TEMPLATES = [
    # Chào hỏi
    "{greeting}",
    "{greeting}, {subject} {verb} {object}",
    "{subject} {verb} {object} {place}",
    "{subject} {verb} {object} {time}",
    "{subject} {verb} {object} {place} {time}",
    
    # Mô tả
    "{subject} là {adjective}",
    "{subject} rất {adjective}",
    "{subject} không {adjective}",
    "{subject} {verb} {object} tại {place}",
    
    # Hỏi đáp
    "{question}",
    "{question} {answer}",
    "{answer}, {subject} {verb} {object}",
    
    # Liên kết
    "{subject} {verb} {object} {conjunction} {subject2} {verb2} {object2}",
    "{subject} {verb} {object} {conjunction} {subject2} {verb2} {object2} {place}",
    
    # Kết thúc
    "{closing}",
    "{subject} {verb} {object}, {closing}",
]

# ==================== TEMPLATE HỘI THOẠI (multi-turn) ====================
DIALOGUE_TEMPLATES = [
    # Chào hỏi đôi khi
    ("A: {greeting}", "B: {greeting2}, {subject} {feeling} không?"),
    ("A: {greeting}", "B: {greeting2}. Tôi {feeling}, còn bạn?"),
    ("A: {greeting2}", "B: {greeting}. Bạn đang làm gì?"),
    
    # Hỏi tên
    ("A: Bạn tên là gì?", "B: Tên tôi là {name}. Còn bạn?"),
    ("A: Tên bạn là gì?", "B: Tôi tên là {name}. Rất vui được biết bạn."),
    
    # Hỏi sức khỏe
    ("A: Bạn khỏe không?", "B: Tôi {feeling}. Còn bạn thế nào?"),
    ("A: Sức khỏe bạn thế nào?", "B: Tôi {feeling}, cảm ơn bạn đã hỏi."),
    
    # Hỏi việc làm
    ("A: Bạn làm nghề gì?", "B: Tôi là {job}. Bạn làm gì?"),
    ("A: Bạn đang làm gì?", "B: Tôi đang {verb} {object}."),
    
    # Hỏi sở thích
    ("A: Bạn thích gì?", "B: Tôi thích {object}. Bạn thích gì?"),
    ("A: Bạn thích màu gì?", "B: Tôi thích màu {color}."),
    
    # Hỏi nơi ở
    ("A: Bạn ở đâu?", "B: Tôi ở {place}."),
    ("A: Bạn từ đâu?", "B: Tôi từ {place}."),
    
    # Hỏi thời gian
    ("A: Bạn bao giờ ngủ?", "B: Tôi ngủ vào {time}."),
    ("A: Bạn đi đâu {time}?", "B: Tôi đi {place} {time}."),
    
    # Cảm xúc
    ("A: Hôm nay bạn cảm thấy thế nào?", "B: Tôi cảm thấy {feeling}."),
    ("A: Bạn vui không?", "B: Tôi {feeling} rất nhiều."),
    
    # Kết thúc hội thoại
    ("A: Tôi phải đi rồi.", "B: {closing}."),
    ("A: {closing}", "B: {closing2}. Hẹn gặp lại."),
    
    # Hội thoại ngắn về thực vật/động vật
    ("A: Con mèo đang làm gì?", "B: Con mèo đang ngủ {place}."),
    ("A: Con chó đang ở đâu?", "B: Con chó đang chơi {place}."),
]

NAMES = ["An", "Bình", "Hà", "Nam", "Lan", "Minh", "Hương", "Dũng", "Mai", "Tuấn"]
JOBS = ["giáo viên", "bác sĩ", "kỹ sư", "lập trình viên", "nhân viên", "sinh viên", "kế toán"]
COLORS = ["đỏ", "xanh", "vàng", "trắng", "đen", "tím", "hồng", "xám", "xanh lá", "xanh da trời"]
GREETINGS2 = ["chào bạn", "chào buổi sáng", "chào buổi chiều", "chào buổi tối", "chào mọi người"]
CLOSINGS2 = ["tạm biệt", "hẹn gặp lại", "chúc bạn một ngày tốt lành", "chúc bạn ngủ ngon"]

# ==================== HÀM SINH ====================

def _fill_single(template):
    repl = {
        "subject": random.choice(SUBJECTS),
        "subject2": random.choice(SUBJECTS),
        "verb": random.choice(VERBS),
        "verb2": random.choice(VERBS),
        "object": random.choice(OBJECTS),
        "adjective": random.choice(ADJECTIVES),
        "place": random.choice(PLACES),
        "time": random.choice(TIMES),
        "conjunction": random.choice(CONJUNCTIONS),
        "greeting": random.choice(GREETINGS),
        "closing": random.choice(CLOSINGS),
        "question": random.choice(QUESTIONS),
        "answer": random.choice(ANSWERS),
    }
    try:
        return template.format(**repl)
    except KeyError:
        return f"{random.choice(GREETINGS)}, {random.choice(SUBJECTS)} {random.choice(VERBS)} {random.choice(OBJECTS)}."


def _fill_dialogue(template_pair):
    a_tpl, b_tpl = template_pair
    repl = {
        "greeting": random.choice(GREETINGS),
        "greeting2": random.choice(GREETINGS2),
        "subject": random.choice(SUBJECTS),
        "feeling": random.choice(FEELINGS),
        "name": random.choice(NAMES),
        "job": random.choice(JOBS),
        "verb": random.choice(VERBS),
        "object": random.choice(OBJECTS),
        "color": random.choice(COLORS),
        "place": random.choice(PLACES),
        "time": random.choice(TIMES),
        "closing": random.choice(CLOSINGS),
        "closing2": random.choice(CLOSINGS2),
    }
    try:
        a = a_tpl.format(**repl)
        b = b_tpl.format(**repl)
    except KeyError:
        a = "A: Chào bạn, bạn khỏe không?"
        b = "B: Tôi khỏe, cảm ơn bạn. Còn bạn thế nào?"
    return f"{a} {b}"


def generate_single_sentences(num_sentences):
    """Sinh câu đơn."""
    sentences = []
    for _ in range(num_sentences):
        tpl = random.choice(SINGLE_TEMPLATES)
        sentences.append(_fill_single(tpl))
    return sentences


def generate_dialogues(num_dialogues):
    """Sinh hội thoại 2 lượt (A: ... B: ...)."""
    dialogues = []
    for _ in range(num_dialogues):
        tpl = random.choice(DIALOGUE_TEMPLATES)
        dialogues.append(_fill_dialogue(tpl))
    return dialogues


def generate_corpus(num_single=80000, num_dialogues=20000, output_path=CORPUS_PATH):
    """Sinh corpus tiếng Việt và lưu vào file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"Đang sinh {num_single} câu đơn...")
    single_sentences = generate_single_sentences(num_single)

    print(f"Đang sinh {num_dialogues} cuộc hội thoại...")
    dialogues = generate_dialogues(num_dialogues)

    all_lines = single_sentences + dialogues
    random.shuffle(all_lines)

    with open(output_path, "w", encoding="utf-8") as f:
        for i, line in enumerate(all_lines):
            f.write(line + "\n")
            if (i + 1) % 20000 == 0:
                print(f"  Đã ghi {i + 1} dòng...")

    total = len(all_lines)
    print(f"Hoàn thành. Tổng {total} dòng lưu tại: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_corpus(num_single=80000, num_dialogues=20000)
