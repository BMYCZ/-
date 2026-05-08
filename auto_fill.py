import pyautogui
import pytesseract
import cv2
import numpy as np
import pyperclip
import time
import pygetwindow as gw
from PIL import Image

# ---------- 安全设置 ----------
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.1

# ---------- Tesseract 路径 ----------
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# ---------- 候选标签列表 ----------
LABEL_CANDIDATES = {
    'qq': [
        "QQ号（必填）否则无法联系", "QQ号码", "QQ账号", "球球号", "企鹅号",
        "腾讯QQ号", "QQ数字号", "个人QQ号", "主Q号", "小号QQ", "QQID",
        "扣扣号", "社交QQ号", "绑定QQ号", "登录QQ号", "企鹅数字号",
        "qq号码", "qq账号", "腾讯qq号", "qq数字号", "个人qq号", "主q号",
        "小号qq", "qqid", "社交qq号", "绑定qq号", "登录qq号",
        "Qq号码", "Qq账号", "腾讯Qq号", "Qq数字号", "个人Qq号", "主Qq号",
        "小号Qq", "Qqid", "社交Qq号", "绑定Qq号", "登录Qq号",
        "qQ号码", "qQ账号", "腾讯qQ号", "qQ数字号", "个人qQ号", "主qQ号",
        "小号qQ", "qQID", "社交qQ号", "绑定qQ号", "登录qQ号",
        "QQ", "qq", "Qq", "qQ",
    ],
    'name': [
        "姓名或CN", "姓名", "全名", "本名", "真名", "大名", "字号",
        "别称", "网名", "笔名", "艺名", "曾用名", "现用名", "真实姓名",
        "法定姓名", "户籍姓名", "圈名", "CN", "cn", "代号", "昵称",
        "自称", "人设名", "皮名", "混圈名", "二次元昵称", "圈内称呼",
        "ID名", "挂名",
    ],
    'phone': [
        "手机号", "手机号码", "电话号", "电话号码", "移动号", "本机号",
        "联系电话", "联系方式", "手机靓号", "入网手机号", "绑定手机号",
        "注册手机号", "备用手机号", "双卡手机号", "电话", "手机",
    ],
}

# ---------- OCR 语言 ----------
LANG = 'chi_sim+eng'

# ---------- 辅助函数 ----------
def preprocess_image(img):
    img_np = np.array(img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    return thresh

def get_active_window_rect():
    try:
        win = gw.getActiveWindow()
        if win and not win.isMinimized:
            return (win.left, win.top, win.width, win.height)
    except:
        pass
    return None

def screen_ocr(rect):
    screenshot = pyautogui.screenshot(region=rect)
    processed = preprocess_image(screenshot)
    data = pytesseract.image_to_data(processed, lang=LANG, output_type=pytesseract.Output.DICT)
    offset_x, offset_y = rect[0], rect[1]
    for i in range(len(data['text'])):
        if data['text'][i].strip():
            data['left'][i] += offset_x
            data['top'][i] += offset_y
    return data

def find_text_position(target, data, min_conf=20):
    target_lower = target.lower()
    for i in range(len(data['text'])):
        conf = int(data['conf'][i])
        if conf < min_conf:
            continue
        word = data['text'][i].strip().lower()
        if not word or len(word) < 2:
            continue
        if target_lower in word or word in target_lower:
            x = data['left'][i]
            y = data['top'][i]
            w = data['width'][i]
            h = data['height'][i]
            return (x + w//2, y + h//2)
    return None

def fuzzy_find_label(field_type, data):
    fuzzy_keys = {
        'qq': ['Q', '号'],
        'name': ['姓', '名', 'CN'],
        'phone': ['手机', '电话', '号码', '方式', '联系'],
    }
    if field_type not in fuzzy_keys:
        return None
    keys = fuzzy_keys[field_type]
    candidates = []
    for i in range(len(data['text'])):
        conf = int(data['conf'][i])
        min_conf = 5 if field_type == 'phone' else 10
        if conf < min_conf:
            continue
        word = data['text'][i].strip().lower()
        if not word:
            continue
        for k in keys:
            if k.lower() in word:
                x = data['left'][i] + data['width'][i] // 2
                y = data['top'][i] + data['height'][i] // 2
                candidates.append((y, x, word, conf))
                break
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0])
    return (candidates[0][1], candidates[0][0])

def find_label_position(field_type, data):
    for alias in LABEL_CANDIDATES[field_type]:
        pos = find_text_position(alias, data, min_conf=15)
        if pos is not None:
            return pos
    return fuzzy_find_label(field_type, data)

def find_input_position(label_pos, data, offset_xy):
    keywords = ["请输入", "在此输入", "填写", "答案", "内容", "输入", "请"]
    best_pos = None
    best_dist = float('inf')
    label_x, label_y = label_pos
    for i in range(len(data['text'])):
        word = data['text'][i].strip()
        if not word:
            continue
        for kw in keywords:
            if kw in word:
                x = data['left'][i] + data['width'][i] // 2
                y = data['top'][i] + data['height'][i] // 2
                if y > label_y:
                    dist = (x - label_x)**2 + (y - label_y)**2
                    if dist < best_dist:
                        best_dist = dist
                        best_pos = (x, y)
                break
    if best_pos:
        return best_pos
    return (label_x + offset_xy, label_y + offset_xy)

def is_dup_input(existing_inputs, new_input, dup_dist):
    for (x, y) in existing_inputs:
        if (x - new_input[0])**2 + (y - new_input[1])**2 < dup_dist**2:
            return True
    return False

def classify_label_word(word):
    word_lower = word.strip().lower()
    for ftype in ['qq', 'name', 'phone']:
        for alias in LABEL_CANDIDATES[ftype]:
            alias_lower = alias.lower()
            if word_lower in alias_lower or alias_lower in word_lower:
                return ftype
    fuzzy_keys = {
        'qq': ['Q', '号'],
        'name': ['姓', '名', 'CN'],
        'phone': ['手机', '电话', '号码', '方式', '联系'],
    }
    for ftype, keys in fuzzy_keys.items():
        for k in keys:
            if k.lower() in word_lower:
                return ftype
    return None

def get_placeholder_words(data):
    keywords = ["请输入", "在此输入", "填写", "答案", "内容", "输入", "请"]
    result = []
    for i in range(len(data['text'])):
        word = data['text'][i].strip()
        if not word:
            continue
        for kw in keywords:
            if kw in word:
                x = data['left'][i] + data['width'][i] // 2
                y = data['top'][i] + data['height'][i] // 2
                result.append((x, y, word))
                break
    return result

def find_nearest_label_above(pos, data):
    px, py = pos
    candidates = []
    placeholder_keys = ["请输入", "在此输入", "填写", "答案", "内容", "输入", "请"]
    for i in range(len(data['text'])):
        word = data['text'][i].strip()
        if not word or len(word) < 2:
            continue
        if any(pk in word for pk in placeholder_keys):
            continue
        conf = int(data['conf'][i])
        if conf < 15:
            continue
        x = data['left'][i] + data['width'][i] // 2
        y = data['top'][i] + data['height'][i] // 2
        if y < py:
            candidates.append((y, x, word))
    if not candidates:
        return None, None
    candidates.sort(key=lambda t: t[0], reverse=True)
    best = candidates[0]
    return best[2], (best[1], best[0])

def get_scaled_pixels():
    screen_width = pyautogui.size().width
    scale = screen_width / 2560.0
    offset_xy = round(30 * scale)
    dup_dist = round(20 * scale)
    print(f"[适配] 屏幕宽度 {screen_width}，缩放系数 {scale:.2f}，偏移量={offset_xy}，重复判定距离={dup_dist}")
    return offset_xy, dup_dist

# ---------- 用户输入函数（含声明及确认） ----------
def get_user_data():
    # 打印法律声明
    print("\n" + "="*50)
    print("作者：Mufeng_BG4LCN")
    print("Q：1796824384")
    print("仅供学习交流使用，禁止用于商业活动。")
    print("本声明的解释及争议解决适用中华人民共和国法律。")
    print("="*50 + "\n")

    while True:
        print("请输入需要填写的信息：")
        # QQ 号
        while True:
            qq = input("QQ号（纯数字）：").strip()
            if qq.isdigit():
                break
            print("QQ号必须为纯数字，请重新输入。")
        # 姓名或昵称
        name = input("姓名/CN：").strip()
        while not name:
            name = input("姓名不能为空，请重新输入：").strip()
        # 手机号
        while True:
            phone = input("手机号（纯数字）：").strip()
            if phone.isdigit() and len(phone) >= 11:
                break
            print("手机号需为11位纯数字，请重新输入。")

        # 显示汇总并确认
        print(f"\n您输入的信息：")
        print(f"  QQ号：{qq}")
        print(f"  姓名/CN：{name}")
        print(f"  手机号：{phone}")
        confirm = input("\n确认无误并开始运行？(y/n，输入 n 则重新填写)：").strip().lower()
        if confirm == 'y':
            return {'qq': qq, 'name': name, 'phone': phone}
        else:
            print("\n已取消，请重新输入。\n")

# ---------- 主流程 ----------
def main():
    print("\n请将腾讯文档收集表窗口切换至前台...")

    # 获取用户填写的数据
    data_to_fill = get_user_data()
    max_retries = 100

    # 获取缩放后的像素量
    offset_xy, dup_dist = get_scaled_pixels()

    field_info = []

    for attempt in range(1, max_retries + 1):
        print(f"\n>>> OCR 尝试 {attempt}/{max_retries}")
        rect = get_active_window_rect()
        if rect is None:
            print("   未检测到活动窗口，0.1 秒后重试...")
            time.sleep(0.1)
            continue

        data = screen_ocr(rect)

        field_info.clear()
        found_types = []
        existing_inputs = []

        for ftype, value in data_to_fill.items():
            label_pos = find_label_position(ftype, data)
            if label_pos is None:
                continue
            input_pos = find_input_position(label_pos, data, offset_xy)
            if input_pos is None:
                continue
            if is_dup_input(existing_inputs, input_pos, dup_dist):
                print(f"   [冲突] {ftype} 输入框坐标与已存在字段重复，忽略")
                continue
            field_info.append((ftype, label_pos, input_pos, value))
            found_types.append(ftype)
            existing_inputs.append(input_pos)

        if 'qq' in found_types and 'name' in found_types:
            print(f"   [成功] 找到必要字段: qq, name {('+ phone' if 'phone' in found_types else '')}")
            break
        else:
            missing_required = [t for t in ['qq', 'name'] if t not in found_types]
            print(f"   [缺失] 必要字段: {missing_required}，等待 0.1 秒后重试...")
            time.sleep(0.1)
    else:
        print("\n已达到最大重试次数，未能找到 qq 和 name，退出。")
        return

    field_info.sort(key=lambda item: (item[2][1], item[2][0]))
    print("\n开始填写字段...")
    for ftype, label_pos, input_pos, value in field_info:
        print(f"   [填写] {ftype} -> {value} （点击位置 {input_pos}）")
        pyautogui.click(input_pos)
        time.sleep(0.1)
        pyautogui.hotkey('ctrl', 'a')
        pyautogui.press('backspace')
        pyperclip.copy(value)
        pyautogui.hotkey('ctrl', 'v')

    # 扫描未填占位符（最多3次）
    print("\n开始扫描未填占位符（最多3次）...")
    for scan_round in range(1, 4):
        print(f"   扫描第 {scan_round} 次")
        rect = get_active_window_rect()
        if rect is None:
            time.sleep(0.5)
            continue
        data = screen_ocr(rect)
        placeholders = get_placeholder_words(data)
        if not placeholders:
            print("   未发现任何占位符，扫描结束")
            break
        filled_this_round = False
        for (px, py, word) in placeholders:
            label_text, label_pos = find_nearest_label_above((px, py), data)
            if label_text is None:
                continue
            ftype = classify_label_word(label_text)
            if ftype is None or ftype not in data_to_fill:
                continue
            value = data_to_fill[ftype]
            print(f"   [补填] 发现未填 {ftype} -> {value} （标签\"{label_text}\" 占位符{word}）")
            pyautogui.click(px, py)
            time.sleep(0.1)
            pyautogui.hotkey('ctrl', 'a')
            pyautogui.press('backspace')
            pyperclip.copy(value)
            pyautogui.hotkey('ctrl', 'v')
            filled_this_round = True
            break
        if not filled_this_round:
            print("   本次扫描未发现可自动填写的占位符")

    # 提交
    rect = get_active_window_rect()
    if rect:
        data = screen_ocr(rect)
        submit_pos = find_text_position("提交", data, min_conf=15)
        if not submit_pos:
            for alt in ["提交表单", "立即提交", "确认提交"]:
                submit_pos = find_text_position(alt, data, min_conf=15)
                if submit_pos:
                    break
        if submit_pos:
            print("\n正在点击提交按钮...")
            pyautogui.click(submit_pos)
            print("表单已成功提交！")
        else:
            print("\n[失败] 未找到提交按钮，请手动点击提交。")
    else:
        print("\n无法获取窗口，请手动提交。")

if __name__ == "__main__":
    main()