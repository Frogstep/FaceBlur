"""GUI localization.

Strings in the code stay in English and double as the lookup key:
``tr("Found {n} face cards", n=3)``. Plural phrases go through ``trn``, which
knows that Russian has three plural forms. The language is chosen once per
window (see MainWindow._set_language); it is stored in QSettings.
"""

from __future__ import annotations

LANGUAGES = {"en": "English", "ru": "Русский"}

_lang = "en"


def set_language(code: str) -> None:
    global _lang
    _lang = code if code in LANGUAGES else "en"


def language() -> str:
    return _lang


def system_language() -> str:
    from PySide6.QtCore import QLocale

    return "ru" if QLocale.system().language() == QLocale.Language.Russian else "en"


def tr(text: str, *args, **kw) -> str:
    """Translate `text`, then fill in {placeholders} (unused ones are ignored)."""
    out = _TABLES.get(_lang, {}).get(text, text)
    return out.format(*args, **kw) if (args or kw) else out


def trn(n: int, one: str, many: str, **kw) -> str:
    """Plural form for n: `one`/`many` are English templates that may use {n}."""
    forms = _PLURALS.get(_lang, {}).get(one)
    if forms is None:
        text = one if n == 1 else many
    else:  # Russian: 1 / 2-4 / 5-20 (with the usual 11-14 exception)
        n10, n100 = abs(n) % 10, abs(n) % 100
        text = forms[0] if n10 == 1 and n100 != 11 else (
            forms[1] if 2 <= n10 <= 4 and not 12 <= n100 <= 14 else forms[2])
    return text.format(n=n, **kw)


HELP_EN = (
    "1. File > Open a video. Before faces are detected you can cut and crop it: drag the corners of the "
    "frame to crop, split the timeline at the playhead (S) and remove the parts you don't need (Delete), "
    "or cut the start and end (I / O). Then click Detect faces: faces are only looked for in what is "
    "left, and they are cached.\n\n"
    "2. In the Review faces tab, every face starts as not blurred. Click the faces you want to blur; "
    "click again to leave a face visible. A card is one face followed continuously, so one person "
    "can have several cards: click each of them.\n\n"
    "3. Scrub the timeline. The red band shows where faces will be blurred "
    "(bright = face detected, dim = bridged gap or drawn area).\n\n"
    "4. Fix mistakes on the video:\n"
    "   • click a box → blur that face or not, or 'Don't blur here' for one frame or track\n"
    "   • drag a rectangle → choose how many seconds to blur it from this frame on "
    "('Until the next blurred part' closes a gap in the red band; SAM 2 tracks it from there)\n\n"
    "5. Render. A safety check then looks for any blurred face that is still recognizable; "
    "flagged frames are listed and marked red on the timeline.\n\n"
    "Keys: Space play/pause, ←/→ frame, Shift+←/→ one second, Home/End.\n"
    "The project (faces to blur, settings, corrections) is saved next to the video as .faceblur.json.")

HELP_SOUNDSYNC = (  # SoundSync's Help > How to use
    "1. Add the recording: the audio file from the better recorder (several files if the recorder split a long "
    "recording; they are played one after another).\n\n"
    "2. Add the videos: one or more (a camera that splits long videos into parts, or separate takes). Files "
    "can also be dropped on the window.\n\n"
    "3. SoundSync compares each video's own sound with the recording and finds where the video lies in it, to "
    "a fraction of a millisecond. It also measures how fast the two devices' clocks drift apart and corrects "
    "that. Where the recording does not reach (it started late or stopped early), the camera's own sound is "
    "used.\n\n"
    "4. Check: play the video (Space) and listen. A switches between the new sound and the camera's sound. "
    "The lanes under the video show both sounds on one time scale: zoom in with the mouse wheel to see claps "
    "and words line up. To move the sound, drag the lower lane, use the nudge buttons (, . for 1 ms, [ ] for "
    "10 ms) or type where the video starts in the recording.\n\n"
    "5. Volume: raise it with the slider (Auto picks a level). A limiter turns the loud peaks down, so they "
    "do not crackle.\n\n"
    "6. Export makes one file per video next to it (or in the folder you choose): <video>.sound.mp4. The video "
    "is copied, not re-encoded; the new sound is AAC 128 kbps mono. The camera's sound can be kept as a "
    "second track.\n\n"
    "The place found for each video is saved next to it as .soundsync.json, so it opens the same way next time.")

_RU = {
    # ---- transport / video side
    "Cancel": "Отмена",
    "Previous second (Shift+Left)": "Назад на секунду (Shift+←)",
    "Previous frame (Left)": "Предыдущий кадр (←)",
    "Play / pause (Space)": "Воспроизведение / пауза (Пробел)",
    "Next frame (Right)": "Следующий кадр (→)",
    "Next second (Shift+Right)": "Вперёд на секунду (Shift+→)",
    "Original": "Оригинал",
    "Rendered output": "Результат",
    "Preview mask": "Предпросмотр маски",
    "Show the mask on the original (box-based; the render also uses SAM 2)":
        "Показать маску на оригинале (по рамкам; при рендере также используется SAM 2)",
    "Show face boxes": "Рамки лиц",
    "Click a face box to blur it or leave it visible. Drag a rectangle to blur an area the detector missed.":
        "Щёлкните по рамке лица, чтобы размыть его или оставить видимым. "
        "Протяните прямоугольник, чтобы размыть область, которую пропустил детектор.",
    "Video": "Видео",
    "Review faces": "Проверка лиц",
    "Open a video to start (File > Open, or drop a file here)":
        "Откройте видео, чтобы начать (Файл > Открыть или перетащите файл сюда)",
    "   frame {f} / {last}": "   кадр {f} / {last}",

    # ---- side panel
    "Face review": "Проверка лиц",
    "Open a video to detect faces.": "Откройте видео, чтобы найти лица.",
    "Open the face review": "Открыть проверку лиц",
    "Mask": "Маска",
    "Pixelate": "Пикселизация",
    "Blur (pixelated first)": "Размытие (поверх пикселизации)",
    "Solid black": "Чёрная заливка",
    "Higher = coarser blocks": "Больше = крупнее блоки",
    "Extra margin around each face box": "Дополнительный отступ вокруг каждой рамки лица",
    "Precise outline with SAM 2 (slower)": "Точный контур с SAM 2 (медленнее)",
    "SAM 2 model": "Модель SAM 2",
    "Bigger models follow the face outline more exactly but render slower. "
    "A model that is not downloaded yet is downloaded on the first render.":
        "Большие модели точнее повторяют контур лица, но рендер идёт медленнее. "
        "Ещё не скачанная модель скачивается при первом рендере.",
    "Auto": "Авто",
    "Auto ({model})": "Авто ({model})",
    "Tiny (fastest)": "Tiny (самая быстрая)",
    "Small": "Small",
    "Base+": "Base+",
    "Large (most precise)": "Large (самая точная)",
    "{model} — downloads on first use": "{model} — скачается при первом рендере",
    "Style": "Стиль",
    "Strength": "Сила",
    "Margin": "Отступ",
    "Corrections": "Исправления",
    "Remove selected correction": "Удалить выбранное исправление",
    "Processing": "Обработка",
    "Device": "Устройство",
    "Auto (GPU if available)": "Авто (GPU, если есть)",
    "GPU (NVIDIA)": "GPU (NVIDIA)",
    "CPU only (slow)": "Только CPU (медленно)",
    "Where face detection, SAM 2 and encoding run. CPU works on any PC but is much slower.":
        "Где выполняются поиск лиц, SAM 2 и кодирование. CPU работает на любом ПК, но гораздо медленнее.",
    "No usable NVIDIA GPU found; everything runs on the CPU (slow).":
        "Подходящая видеокарта NVIDIA не найдена; всё выполняется на CPU (медленно).",
    "No usable NVIDIA GPU found. Choose Auto or CPU.":
        "Подходящая видеокарта NVIDIA не найдена. Выберите «Авто» или «CPU».",
    "faces": "лица",
    "decode": "декодирование",
    "encode": "кодирование",
    "Render": "Рендер",
    "Output file": "Выходной файл",
    "Choose the output file": "Выбрать выходной файл",
    "Format": "Формат",
    "H.265 (smaller file)": "H.265 (файл меньше)",
    "H.264 (plays everywhere)": "H.264 (открывается везде)",
    "H.265 needs about half the size for the same picture; H.264 also plays in every browser and on old devices":
        "H.265 даёт то же качество при примерно вдвое меньшем файле; H.264 открывается в любом браузере "
        "и на старых устройствах",
    "Quality": "Качество",
    "Best": "Наилучшее",
    "High": "Высокое",
    "Medium": "Среднее",
    "Small file": "Маленький файл",
    "Higher quality makes a bigger file": "Чем выше качество, тем больше файл",
    "This project uses the exact setting {n} (lower = better); choosing a level replaces it":
        "В этом проекте задано точное значение {n} (меньше = лучше); выбор уровня заменит его",
    "Render  (Ctrl+R)": "Рендер  (Ctrl+R)",
    "Safety check": "Проверка безопасности",
    "Runs automatically after rendering.": "Запускается автоматически после рендера.",
    "Run safety check after rendering": "Проверка безопасности после рендера",
    "Re-detect faces in the output and flag frames where a masked face may still be recognizable (slower)":
        "Повторно найти лица в результате и отметить кадры, где скрытое лицо всё ещё узнаваемо (медленнее)",
    "Off. Tick “Run safety check after rendering” to run it.":
        "Выключена. Отметьте «Проверка безопасности после рендера», чтобы запустить её.",
    "Skipped (turned off for this render).": "Пропущена (выключена для этого рендера).",

    # ---- menus
    "&File": "&Файл",
    "&Open video or project…": "&Открыть видео или проект…",
    "&Save project": "&Сохранить проект",
    "Save project &as…": "Сохранить проект &как…",
    "Detect faces again (discard cache)": "Найти лица заново (сбросить кэш)",
    "E&xit": "В&ыход",
    "&Language": "&Язык",
    "&Help": "&Справка",
    "How to use": "Как пользоваться",
    "Language": "Язык",
    "Finish or cancel the current job before changing the language.":
        "Дождитесь окончания текущей задачи или отмените её, прежде чем менять язык.",

    # ---- files
    "Videos": "Видео",
    "All files": "Все файлы",
    "Open video or project": "Открыть видео или проект",
    "Open video or project…": "Открыть видео или проект…",
    "Video or project": "Видео или проект",
    "Cannot open": "Не удалось открыть",
    "Save failed": "Не удалось сохранить",
    "Saved {path}": "Сохранено: {path}",
    "Save project": "Сохранить проект",
    "FaceBlur project": "Проект FaceBlur",
    "Unsaved changes": "Несохранённые изменения",
    "Save changes to the project first?": "Сначала сохранить изменения в проекте?",
    "Busy": "Идёт работа",
    "A job is running. Cancel it and quit?": "Выполняется задача. Отменить её и выйти?",
    "Output video": "Выходное видео",
    "MP4 video": "Видео MP4",

    # ---- startup
    "Starting…": "Запуск…",
    "Loading components…": "Загрузка компонентов…",
    "Opening the window…": "Открытие окна…",

    # ---- VideoCut (faceblur/videocut) and opening it from FaceBlur
    "Cut the original in VideoCut…": "Вырезать части оригинала в VideoCut…",
    "Cut the blurred video in VideoCut…": "Вырезать части размытого видео в VideoCut…",
    "&Open video…": "&Открыть видео…",
    "Open video…": "Открыть видео…",
    "Open video": "Открыть видео",
    "&Export": "&Экспорт",
    "Export": "Экспорт",
    "Export  (Ctrl+E)": "Экспорт  (Ctrl+E)",
    "Exporting": "Экспорт",
    "Exporting…": "Экспорт…",
    "Export cancelled.": "Экспорт отменён.",
    "Finish or cancel the export first.": "Сначала дождитесь окончания экспорта или отмените его.",
    "An export is running. Cancel it and quit?": "Идёт экспорт. Отменить его и выйти?",
    "Cut": "Нарезка",
    "Keep the whole video": "Оставить всё видео",
    "Remove all splits and cuts": "Убрать все разрезы и удалённые части",
    "Keeps {kept} of {total} ({parts}).": "Остаётся {kept} из {total} ({parts}).",
    "The whole video ({total}). Split it and remove the parts you don't need.":
        "Всё видео ({total}). Разрежьте его и удалите ненужные части.",
    "Reading the keyframes…": "Чтение ключевых кадров…",
    "Could not read the keyframes: ": "Не удалось прочитать ключевые кадры: ",
    "Could not save the cuts: {e}": "Не удалось сохранить нарезку: {e}",
    "The cuts saved for this video were restored.": "Нарезка, сохранённая для этого видео, восстановлена.",
    "{n} of the parts start between keyframes, so the copy starts a little earlier: {s} s more in all "
    "(shaded yellow).":
        "Частей, которые начинаются между ключевыми кадрами: {n}. Их копия начинается чуть раньше: "
        "всего на {s} с больше (отмечено жёлтым).",
    "Keyframe ⇤": "Ключевой кадр ⇤",
    "Keyframe ⇥": "Ключевой кадр ⇥",
    "Go to the keyframe before the playhead (Ctrl+Left): a part that starts there is cut exactly":
        "К ключевому кадру перед позицией (Ctrl+←): часть, которая начинается на нём, вырезается точно",
    "Go to the next keyframe (Ctrl+Right)": "К следующему ключевому кадру (Ctrl+→)",
    "keyframe": "ключевой кадр",
    "no sound": "без звука",
    "Same format, size and quality as the original: the video and sound are copied, not re-encoded.":
        "Тот же формат, размер и качество, что у оригинала: видео и звук копируются без перекодирования.",
    "Same format as the original": "Тот же формат, что у оригинала",
    "Saved {name} ({size} MB).": "Сохранено: {name} ({size} МБ).",
    "Show in folder": "Показать в папке",
    "The folder {folder} does not exist.": "Папка {folder} не существует.",
    "The output must have the same format as the original ({ext}): the video is copied, not converted.":
        "Результат должен быть в том же формате, что и оригинал ({ext}): видео копируется, а не "
        "преобразуется.",
    "This file has no video frames.": "В этом файле нет кадров видео.",
    "  ·  about {left} left": "  ·  осталось около {left}",
    "Split at the playhead (S) and remove the parts you don't need (Delete), or cut the start and end "
    "(I / O). Crop: drag the corners or edges of the frame. Only cutting is done without re-encoding.":
        "Разрежьте в позиции воспроизведения (S) и удалите ненужные части (Delete) или обрежьте начало и "
        "конец (I / O). Кадр: перетащите углы или края рамки. Без перекодирования делается только нарезка.",
    "turned left": "повёрнуто влево",
    "turned right": "повёрнуто вправо",
    "turned upside down": "перевёрнуто",
    "cropped": "обрезано",
    "Picture: {what}, {w} × {h}.": "Изображение: {what}, {w} × {h}.",
    "The picture is turned or cropped, so the video is re-encoded in this format and quality (slower than a "
    "copy). Every part starts exactly where it is marked.":
        "Изображение повёрнуто или обрезано, поэтому видео перекодируется в этом формате и качестве (дольше, "
        "чем копирование). Каждая часть начинается точно там, где отмечена.",
    "A re-encoded video can be saved as {exts}.": "Перекодированное видео можно сохранить как {exts}.",
    "1. File > Open a video (or drop it on the window).\n\n"
    "2. Mark what to keep: split the timeline at the playhead (S) and remove the parts you don't need "
    "(Delete; again brings a part back), or cut everything before or after the playhead (I / O). "
    "Ctrl+Z / Ctrl+Y undo and redo. Play skips the removed parts.\n\n"
    "3. Export. The kept parts are joined into one file, copied as they are: no re-encoding, so the "
    "quality, size and shape stay the same and it only takes as long as copying the file.\n\n"
    "Without re-encoding a part can only start on a keyframe (the small ticks under the timeline), so "
    "each part starts at the keyframe at or before where you marked it; the frames this adds are shaded "
    "yellow. At the end of a part the last frame or two may be out of order.\n\n"
    "Turn and crop: Turn left / Turn right turn a video filmed on its side. To crop, drag the corners or "
    "edges of the frame, drag inside it to move it, or drag outside it to draw a new one; Full frame "
    "removes the crop. A turned or cropped video can't be copied, so it is re-encoded in the format and "
    "quality you choose under Export. That takes longer, but every part then starts exactly where you "
    "marked it.\n\n"
    "Keys: Space play/pause, ←/→ frame, Shift+←/→ one second, Home/End.\n"
    "The cuts, turn and crop are saved next to the video as .videocut.json, so the video opens with them next time.": (
        "1. Файл > Открыть видео (или перетащите его в окно).\n\n"
        "2. Отметьте, что оставить: разрежьте шкалу в позиции воспроизведения (S) и удалите ненужные части "
        "(Delete; повторное нажатие возвращает часть) или обрежьте всё до или после позиции (I / O). "
        "Ctrl+Z / Ctrl+Y — отменить и повторить. При воспроизведении удалённые части пропускаются.\n\n"
        "3. Экспорт. Оставшиеся части соединяются в один файл и копируются как есть: без перекодирования, "
        "поэтому качество, размер и пропорции не меняются, а занимает это не дольше копирования файла.\n\n"
        "Без перекодирования часть может начинаться только с ключевого кадра (маленькие отметки под шкалой), "
        "поэтому каждая часть начинается с ключевого кадра в отмеченном месте или перед ним; добавленные так "
        "кадры отмечены жёлтым. В конце части последние один-два кадра могут идти не по порядку.\n\n"
        "Поворот и кадр: «Повернуть влево» / «Повернуть вправо» поворачивают видео, снятое боком. Чтобы "
        "обрезать кадр, перетащите углы или края рамки, перетащите её изнутри, чтобы сдвинуть, или нарисуйте "
        "новую снаружи; «Весь кадр» убирает обрезку. Повёрнутое или обрезанное видео нельзя скопировать, "
        "поэтому оно перекодируется в формате и качестве, выбранных в разделе «Экспорт». Это дольше, зато "
        "каждая часть начинается точно там, где отмечена.\n\n"
        "Клавиши: Пробел — воспроизведение/пауза, ←/→ — кадр, Shift+←/→ — секунда, Home/End.\n"
        "Нарезка (с поворотом и кадром) сохраняется рядом с видео как .videocut.json и восстанавливается при "
        "следующем открытии."),

    # ---- detection
    "Detecting faces": "Поиск лиц",
    "Detecting faces…": "Поиск лиц…",
    "Loading face models": "Загрузка моделей лиц",
    "Preparing face cards": "Подготовка карточек лиц",
    "Loading SAM 2": "Загрузка SAM 2",
    "Downloading the SAM 2 model": "Скачивание модели SAM 2",
    "Rendering": "Рендер",
    "Saving the video": "Сохранение видео",
    "Note: variable frame rate video; the output will use a constant frame rate.":
        "Примечание: у видео переменная частота кадров; результат будет с постоянной частотой.",
    "Found {cards} in {frames} frames.": "Найдено карточек лиц: {n} (кадров в видео: {frames}).",
    "Detect faces again": "Найти лица заново",
    "Discard cached detections and scan the whole video again?\n"
    "Face cards will change, so all face labels and corrections are cleared.":
        "Удалить кэш распознавания и заново просканировать всё видео?\n"
        "Карточки лиц изменятся, поэтому выбор лиц для размытия и исправления будут сброшены.",
    "Detecting faces: {pct}% ({done} of {total} frames)": "Поиск лиц: {pct}% (кадров: {done} из {total})",
    ", about {left} left.": ", осталось около {left}.",
    "\nYou can scrub the video meanwhile; results are cached for next time.":
        "\nПока можно просматривать видео; результаты сохранятся в кэш.",
    "Face detection was cancelled. Use File › Detect faces again to restart it.":
        "Поиск лиц отменён. Чтобы запустить его снова, выберите Файл › Найти лица заново.",
    "starting…": "запуск…",
    "%p%  ·  frame {done} / {total}": "%p%  ·  кадр {done} / {total}",
    "  ·  {rate} fps  ·  about {left} left": "  ·  {rate} к/с  ·  осталось около {left}",
    "{s} s": "{s} с",
    "{m} min {s} s": "{m} мин {s} с",
    "{h} h {m} min": "{h} ч {m} мин",
    "{label} cancelled.": "{label}: отменено.",
    "Failed: ": "Ошибка: ",
    "Error": "Ошибка",
    "Cancelling…": "Отмена…",

    # ---- blur choice
    "No faces found. You can still drag boxes onto the video to blur areas.":
        "Лица не найдены. Вы всё равно можете рисовать рамки на видео, чтобы размыть области.",
    "Click the faces to blur in the Review faces tab.": "Нажмите на лица, которые нужно размыть, на вкладке «Проверка лиц».",
    "Review faces ({n} blurred)": "Проверка лиц (размыть: {n})",

    # ---- corrections / overlays / context menus
    "whole track": "весь трек",
    "this frame": "только этот кадр",
    "✕  {time} (frame {frame}): not masked, {what}": "✕  {time} (кадр {frame}): не размывать, {what}",
    "▢  {start} → {end} (frame {frame}): blurred area, {secs} s":
        "▢  {start} → {end} (кадр {frame}): размытая область, {secs} с",
    "Double-click to go there. Right-click a drawn area to change its duration.":
        "Двойной щелчок — перейти туда. Правый щелчок по нарисованной области — изменить длительность.",
    "still recognizable {s}": "всё ещё узнаваемо {s}",
    "{tag} not blurred here": "{tag} здесь не размывается",
    "{tag} blur": "{tag} размыть",
    "blur (nearby)": "размыть (рядом)",
    "blur (bridged)": "размыть (заполнено)",
    "blur (drawn)": "размыть (нарисовано)",
    "Drawn area, {start} → {end}": "Нарисованная область, {start} → {end}",
    "Change duration…": "Изменить длительность…",
    "Change duration": "Изменить длительность",
    "new area": "новая область",
    "Remove this drawn area": "Удалить эту область",
    "Blur this face here again": "Снова размывать это лицо здесь",
    "Blur face #{num}": "Размыть лицо #{num}",
    "Don't blur face #{num}": "Не размывать лицо #{num}",
    "Show face #{num} in the list": "Показать лицо #{num} в списке",
    "Don't blur here — this frame only": "Не размывать здесь — только этот кадр",
    "Don't blur here — while followed continuously": "Не размывать здесь — пока лицо непрерывно отслеживается",
    "Every frame where this face is followed continuously": "Все кадры, где это лицо непрерывно отслеживается",
    "Blur this face from here…": "Размыть это лицо отсюда…",
    "Blur this area": "Размыть эту область",
    "Blur for": "Размывать",
    " s": " с",
    "Until the next blurred part": "До следующей размытой части",
    "Up to {time} (frame {f}), where the blur starts again": "До {time} (кадр {f}), где размытие начинается снова",
    "Nothing is blurred later in the video": "Дальше в видео ничего не размывается",
    "Until the end of the video": "До конца видео",
    "{frames}: {start} → {end} (frames {a}–{b})": "{frames}: {start} → {end} (кадры {a}–{b})",

    # ---- render / safety
    "Nothing to blur": "Нечего размывать",
    "No face is marked to blur yet. Click the faces to blur in the Review faces tab, or drag a box onto the video.":
        "Ни одно лицо пока не выбрано для размытия. Нажмите на нужные лица на вкладке «Проверка лиц» "
        "или нарисуйте рамку на видео.",
    "Output": "Выходной файл",
    "Choose an output file first.": "Сначала выберите выходной файл.",
    "The output must be a different file from the original video.":
        "Выходной файл должен отличаться от исходного видео.",
    "Overwrite": "Перезапись",
    "{name} exists. Overwrite it?": "Файл {name} уже существует. Перезаписать?",
    "Waiting for render…": "Ожидание рендера…",
    "Wrote {name}: {frames} frames at {fps} fps. Frames with no mask at all: {unmasked}.":
        "Записан файл {name} (кадров: {frames}, {fps} к/с). Кадров совсем без маски: {unmasked}.",
    "Output found; no safety check on record for it.": "Результат найден, но проверки безопасности для него нет.",
    "Passed.": "Пройдено.",
    "No masked face is recognizable on any output frame.":
        "Ни одно скрытое лицо не узнаётся ни на одном кадре результата.",
    "{n} frame(s) need a look.": "Кадров, требующих внимания: {n}.",
    "A masked face may still be recognizable. Click to view, fix with a drawn box, and render again.":
        "Скрытое лицо может всё ещё узнаваться. Щёлкните, чтобы посмотреть, исправьте нарисованной рамкой "
        "и запустите рендер снова.",
    "{time} (frame {frame}) — similarity {sim}": "{time} (кадр {frame}) — сходство {sim}",

    # ---- review tab
    "Click to blur this face, or to leave it visible": "Щёлкните, чтобы размыть это лицо или оставить его видимым",
    "Show in video": "Показать в видео",
    "Show this face in the video": "Показать это лицо в видео",
    "BLURRED": "РАЗМЫТЬ",
    "Not blurred": "Не размывать",
    "Every face stays visible until you choose to blur it. <b>Click a face to blur it</b>; click it again to "
    "leave it visible. Keys: <b>↑/↓</b> move, <b>Space</b> switch, <b>Enter</b> show in the video.":
        "Все лица остаются видимыми, пока вы не решите их размыть. <b>Щёлкните по лицу, чтобы размыть его</b>; "
        "щёлкните ещё раз, чтобы оставить его видимым. Клавиши: <b>↑/↓</b> — переход, <b>Пробел</b> — "
        "переключить, <b>Enter</b> — показать в видео.",
    "Blur all": "Размыть все",
    "Blur none": "Убрать размытие",
    "Remove the blur from all {n} faces?": "Убрать размытие со всех лиц ({n})?",
    "Show": "Показать",
    "All faces": "Все лица",
    "Blurred": "Размыть",
    "No faces were found in this video.": "В этом видео лица не найдены.",

    # ---- cut & crop
    "⇤ Start here": "⇤ Начать здесь",
    "Cut everything before the playhead (I)": "Вырезать всё до позиции воспроизведения (I)",
    "End here ⇥": "Закончить здесь ⇥",
    "Cut everything after the playhead (O)": "Вырезать всё после позиции воспроизведения (O)",
    "Split": "Разрезать",
    "Undo": "Отменить",
    "Redo": "Повторить",
    "Split the part under the playhead (S)": "Разрезать часть в позиции воспроизведения (S)",
    "Remove part": "Удалить часть",
    "Bring part back": "Вернуть часть",
    "Remove the part under the playhead, or bring it back (Delete)":
        "Удалить часть в позиции воспроизведения или вернуть её (Delete)",
    "Crop": "Кадр",
    "Free": "Свободно",
    "Shape of the crop": "Пропорции кадра",
    "Full frame": "Весь кадр",
    "Remove the crop": "Убрать кадрирование",
    "Turn the video left (90° counterclockwise), e.g. when the camera filmed on its side":
        "Повернуть видео влево (на 90° против часовой стрелки), например если камера снимала на боку",
    "Turn the video right (90° clockwise), e.g. when the camera filmed on its side":
        "Повернуть видео вправо (на 90° по часовой стрелке), например если камера снимала на боку",
    "Turn left": "Повернуть влево",
    "Turn right": "Повернуть вправо",
    ", turned right": ", повёрнуто вправо",
    ", upside down": ", перевёрнуто",
    ", turned left": ", повёрнуто влево",
    "Faces at any angle (slower)": "Лица под любым углом (медленнее)",
    "Click “Change cut & crop…” to change this; faces are then detected again.":
        "Чтобы изменить, нажмите «Изменить обрезку и кадр…»; лица будут найдены заново.",
    "Also find sideways and upside-down faces (camera on its side, people lying down). "
    "Face detection takes about 4 times longer.":
        "Находить и лица, повёрнутые набок или вверх ногами (камера на боку, люди лёжа). "
        "Поиск лиц идёт примерно в 4 раза дольше.",
    "Undo (Ctrl+Z)": "Отменить (Ctrl+Z)",
    "Redo (Ctrl+Y)": "Повторить (Ctrl+Y)",
    "Crop: drag the corners or edges of the frame (drag outside it to draw a new crop). "
    "Cut: split at the playhead (S) and remove the parts you don't need (Delete), or cut the "
    "start and end (I / O). Faces are only looked for in what is left.":
        "Кадр: тяните за углы или края кадра (протяните снаружи, чтобы нарисовать новый). "
        "Обрезка: разрежьте в позиции воспроизведения (S) и удалите ненужные части (Delete) или обрежьте "
        "начало и конец (I / O). Лица ищутся только в том, что осталось.",
    "Cut & crop": "Обрезка и кадр",
    "Change cut & crop…": "Изменить обрезку и кадр…",
    "Detect faces  ▶": "Найти лица  ▶",
    "Back to the faces (nothing changed)": "Вернуться к лицам (без изменений)",
    "Cut and crop the video if you need to, then click Detect faces.":
        "При необходимости обрежьте и кадрируйте видео, затем нажмите «Найти лица».",
    "Changing the cut or crop means detecting the faces again. This clears your choices "
    "({faces} chosen to blur, {fixes} corrections). Continue?":
        "После изменения обрезки или кадра лица придётся искать заново. Ваш выбор будет сброшен "
        "(выбрано для размытия: {faces}, исправлений: {fixes}). Продолжить?",
    "At least one part of the video must stay.": "Хотя бы одна часть видео должна остаться.",
    "Keeps {kept} of {total} ({parts})": "Остаётся {kept} из {total} ({parts})",
    "The whole video ({total})": "Всё видео ({total})",
    "cropped to {w} × {h}": "кадр {w} × {h}",
    "full frame {w} × {h}": "весь кадр {w} × {h}",
    "  · cut": "  · вырезано",

    # ---- reset
    "Reset project…": "Сбросить проект…",
    "Reset project": "Сброс проекта",
    "Start over with this video: deletes the detected faces, your choices, corrections, cut & crop and the "
    "work folder": "Начать с этим видео заново: удаляет найденные лица, ваш выбор, исправления, обрезку и кадр, "
                   "а также рабочую папку",
    "Reset the project for {name}?\n\n"
    "This deletes the detected faces, your choice of faces to blur, the corrections, "
    "the cut & crop and the settings, and the work folder:\n{work}\n\n"
    "The video itself and rendered videos are kept. This cannot be undone.":
        "Сбросить проект для {name}?\n\n"
        "Будут удалены найденные лица, выбор лиц для размытия, исправления, обрезка и кадр, настройки, "
        "а также рабочая папка:\n{work}\n\n"
        "Само видео и готовые результаты останутся. Отменить это нельзя.",
    "Could not delete everything:": "Не удалось удалить всё:",
    "Project reset: {name} is open as a new video.": "Проект сброшен: {name} открыто как новое видео.",

    # ---- SoundSync
    "Replace the sound (SoundSync)…": "Заменить звук (SoundSync)…",
    "Add the recording and the videos: where each video lies in the recording is found by comparing the "
    "sounds. Listen to check it (A switches between the new and the camera's sound), nudge it if needed, "
    "then export.":
        "Добавьте запись и видео: место каждого видео в записи находится сравнением звука. Послушайте, чтобы "
        "проверить (A переключает новый звук и звук камеры), при необходимости сдвиньте звук, затем экспортируйте.",
    "Sound files": "Звуковые файлы",
    "Camera": "Камера",
    "Recording": "Запись",
    "Switch between the new sound and the camera's own sound (A)": "Переключить новый звук и собственный звук камеры (A)",
    "Zoom in": "Крупнее",
    "Zoom the sound lanes in around the playhead (mouse wheel over the lanes)":
        "Увеличить звуковые дорожки вокруг позиции воспроизведения (колесо мыши над дорожками)",
    "Whole video": "Всё видео",
    "Move the sound:": "Сдвиг звука:",
    "◀ 1 frame": "◀ 1 кадр",
    "1 frame ▶": "1 кадр ▶",
    "Sound one frame earlier": "Звук на один кадр раньше",
    "Sound one frame later": "Звук на один кадр позже",
    "Sound 10 ms earlier ([)": "Звук на 10 мс раньше ([)",
    "Sound 1 ms earlier (,)": "Звук на 1 мс раньше (,)",
    "Sound 1 ms later (.)": "Звук на 1 мс позже (.)",
    "Sound 10 ms later (])": "Звук на 10 мс позже (])",
    "How far the sound was moved from where it was found (+ = later, − = earlier)":
        "Насколько звук сдвинут от найденного места (+ = позже, − = раньше)",
    "Back to found": "Как было найдено",
    "Put the sound back where it was found": "Вернуть звук на найденное место",
    "All videos together": "Все видео вместе",
    "Move the sound of every video by the same amount (e.g. when the camera's sound is always a little late)":
        "Сдвигать звук всех видео на одну величину (например, когда звук камеры всегда немного опаздывает)",
    "No recording yet.": "Записи пока нет.",
    "Add recording…": "Добавить запись…",
    "Add recording": "Добавить запись",
    "Add &recording…": "Добавить &запись…",
    "The sound file(s) from the better recorder": "Звуковой файл (или файлы) с лучшего рекордера",
    "Clear": "Убрать",
    "Stereo:": "Стерео:",
    "Both channels mixed": "Оба канала вместе",
    "Left channel only": "Только левый канал",
    "Right channel only": "Только правый канал",
    "The output is mono. For a recorder with a different microphone on each channel, pick the better one.":
        "Результат — моно. Если у рекордера на каждом канале свой микрофон, выберите лучший.",
    "Add videos…": "Добавить видео…",
    "Add videos": "Добавить видео",
    "Add &videos…": "Добавить &видео…",
    "Remove": "Убрать",
    "Take the selected video off the list": "Убрать выбранное видео из списка",
    "Sync": "Синхронизация",
    "Starts in the recording at": "Начало в записи:",
    "Where the selected video's first frame is in the recording. Type a place to put the sound there by hand.":
        "Где в записи находится первый кадр выбранного видео. Введите место, чтобы поставить звук туда вручную.",
    "Correct the clock drift": "Исправлять расхождение часов",
    "Find again": "Найти заново",
    "Compare the sounds again and forget the nudges": "Сравнить звук заново и забыть ручные сдвиги",
    "Volume": "Громкость",
    "Auto": "Авто",
    "Pick a volume from how loud the recording is": "Подобрать громкость по тому, насколько громкая запись",
    "Loud peaks are turned down smoothly (limiter), so raising the volume does not crackle.":
        "Громкие пики плавно приглушаются (лимитер), поэтому прибавка громкости не даёт треска.",
    "Replace the camera's sound": "Заменить звук камеры",
    "Keep the camera's sound as a second track": "Оставить звук камеры второй дорожкой",
    "Next to each video": "Рядом с каждым видео",
    "Folder for the new files (empty: next to each video)": "Папка для новых файлов (пусто — рядом с каждым видео)",
    "Folder for the new files": "Папка для новых файлов",
    "Choose the folder": "Выбрать папку",
    "One new file per video, <name>.sound.mp4: the video is copied (no quality loss), the new sound is AAC "
    "128 kbps mono.":
        "Новый файл для каждого видео, <имя>.sound.mp4: видео копируется (без потери качества), новый звук — "
        "AAC 128 кбит/с моно.",
    "Open in VideoCut": "Открыть в VideoCut",
    "Open the selected video's new file in VideoCut, to cut it": "Открыть новый файл выбранного видео в VideoCut, чтобы обрезать его",
    "Open the new file in VideoCut": "Открыть новый файл в VideoCut",
    "Finish or cancel the current job first.": "Сначала дождитесь окончания текущей задачи или отмените её.",
    "This file has no sound.": "В этом файле нет звука.",
    "Could not read how long this file is.": "Не удалось узнать длительность файла.",
    "{n} files, {total} in all, played one after another.": "Файлов: {n}, всего {total}, идут один за другим.",
    "The places saved for these videos were restored.": "Сохранённые места для этих видео восстановлены.",
    "Reading the recording": "Чтение записи",
    "Reading the videos' sound": "Чтение звука видео",
    "Reading the sound": "Чтение звука",
    "Matching": "Поиск места",
    "Preparing the sound": "Подготовка звука",
    "Comparing the sounds…": "Сравнение звука…",
    "Clock drift found and corrected (see Sync).": "Найдено и исправлено расхождение часов (см. «Синхронизация»).",
    "Cancelled.": "Отменено.",
    "at {t}": "с {t}",
    "(partly no recording)": "(частично без записи)",
    "Found by its sound ({k} of {n} checks agree).": "Найдено по звуку (совпадают {k} проверок из {n}).",
    "Found, but not for sure ({k} of {n} checks agree): check it by ear.":
        "Найдено, но не наверняка (совпадают {k} проверок из {n}): проверьте на слух.",
    "Not found by its sound: placed right after the previous video, or by the files' times. Check it.":
        "По звуку не найдено: поставлено сразу после предыдущего видео или по времени файлов. Проверьте.",
    "Not found. Drag the recording lane or type where the video starts in the recording.":
        "Не найдено. Перетащите дорожку записи или введите, где в записи начинается видео.",
    "Placed by hand.": "Поставлено вручную.",
    "Add the recording.": "Добавьте запись.",
    "Starts at {t} in the recording.": "Начинается в записи с {t}.",
    "Moved by hand: {ms} ms.": "Сдвинуто вручную: {ms} мс.",
    "No recording for {a}–{b}: the camera's sound is used there.": "Нет записи для {a}–{b}: там используется звук камеры.",
    "⚠ Overlaps the previous video by {s} s in the recording: check the order of the videos or the place found.":
        "⚠ Перекрывается с предыдущим видео на {s} с в записи: проверьте порядок видео или найденное место.",
    "Follows the previous video without a break.": "Идёт сразу за предыдущим видео, без перерыва.",
    "Starts {t} after the previous video ends.": "Начинается через {t} после конца предыдущего видео.",
    "No clock drift between the devices.": "Часы устройств не расходятся.",
    "The recorder's clock runs {ppm} ppm {way} than the camera's: {ms} ms over this video.":
        "Часы рекордера идут на {ppm} ppm {way}, чем у камеры: {ms} мс за это видео.",
    "faster": "быстрее",
    "slower": "медленнее",
    "Corrected.": "Исправлено.",
    "Not corrected.": "Не исправлено.",
    "Hearing: camera (A)": "Слышно: камера (A)",
    "Hearing: new sound (A)": "Слышно: новый звук (A)",
    "Preparing the sound…": "Подготовка звука…",
    "Could not prepare the sound: ": "Не удалось подготовить звук: ",
    "These videos were not found by their sound, so their new sound may be out of place:\n{names}\n\n"
    "Export anyway?":
        "Эти видео не найдены по звуку, поэтому новый звук может стоять не на месте:\n{names}\n\n"
        "Всё равно экспортировать?",
    "These files exist:\n{names}\n\nOverwrite them?": "Эти файлы уже есть:\n{names}\n\nПерезаписать их?",
    "Partly with the camera's sound (no recording there): {names}": "Частично со звуком камеры (там нет записи): {names}",
    "Could not save the places found: {e}": "Не удалось сохранить найденные места: {e}",
    "The camera's own sound is {s} s {way} than its picture (a wrong sample rate): it is stretched to the "
    "picture's length.":
        "Собственный звук камеры на {s} с {way} её изображения (неверная частота дискретизации): он растянут "
        "до длины изображения.",
    "shorter": "короче",
    "longer": "длиннее",
    HELP_SOUNDSYNC: (
        "1. Добавьте запись: звуковой файл с лучшего рекордера (несколько файлов, если рекордер разбил длинную "
        "запись; они идут один за другим).\n\n"
        "2. Добавьте видео: одно или несколько (камера, которая делит длинное видео на части, или отдельные "
        "дубли). Файлы можно и перетащить на окно.\n\n"
        "3. SoundSync сравнивает собственный звук каждого видео с записью и находит, где видео в ней лежит, с "
        "точностью до долей миллисекунды. Он также измеряет, насколько расходятся часы двух устройств, и "
        "исправляет это. Там, где записи нет (она началась позже или закончилась раньше), используется "
        "собственный звук камеры.\n\n"
        "4. Проверка: включите видео (Пробел) и слушайте. A переключает новый звук и звук камеры. Дорожки под "
        "видео показывают оба звука на одной шкале времени: увеличьте колесом мыши, чтобы увидеть, как совпадают "
        "хлопки и слова. Чтобы сдвинуть звук, перетащите нижнюю дорожку, нажимайте кнопки сдвига (, . — 1 мс, "
        "[ ] — 10 мс) или введите, где видео начинается в записи.\n\n"
        "5. Громкость: прибавьте ползунком («Авто» подбирает уровень). Лимитер приглушает громкие пики, чтобы "
        "они не трещали.\n\n"
        "6. Экспорт создаёт по файлу на каждое видео рядом с ним (или в выбранной папке): <видео>.sound.mp4. "
        "Видео копируется без перекодирования; новый звук — AAC 128 кбит/с моно. Звук камеры можно оставить "
        "второй дорожкой.\n\n"
        "Найденное место для каждого видео сохраняется рядом с ним как .soundsync.json, поэтому в следующий раз "
        "оно откроется так же."),

    # ---- help
    HELP_EN: (
        "1. Файл > Открыть видео. До поиска лиц видео можно обрезать: потяните за углы кадра, чтобы "
        "кадрировать, разрежьте шкалу в позиции воспроизведения (S) и удалите ненужные части (Delete) "
        "или обрежьте начало и конец (I / O). Затем нажмите «Найти лица»: лица ищутся только в "
        "оставшейся части и сохраняются в кэш.\n\n"
        "2. На вкладке «Проверка лиц» все лица сначала не размыты. Нажмите на лица, которые нужно размыть; "
        "повторное нажатие оставляет лицо видимым. Карточка — это одно лицо, которое непрерывно отслеживается, "
        "поэтому у одного человека может быть несколько карточек: нажмите на каждую.\n\n"
        "3. Просмотрите временную шкалу. Красная полоса показывает, где лица будут размыты "
        "(ярко — лицо найдено, тускло — заполненный пропуск или нарисованная область).\n\n"
        "4. Исправляйте ошибки прямо на видео:\n"
        "   • щелчок по рамке → размыть это лицо или нет, либо «Не размывать здесь» для кадра или трека\n"
        "   • протяните прямоугольник → выберите, сколько секунд размывать его начиная с этого кадра "
        "(«До следующей размытой части» закрывает пропуск в красной полосе; дальше её отслеживает SAM 2)\n\n"
        "5. Рендер. Затем проверка безопасности ищет размытые лица, которые всё ещё можно узнать; "
        "такие кадры выводятся списком и отмечаются красным на шкале.\n\n"
        "Клавиши: Пробел — воспроизведение/пауза, ←/→ — кадр, Shift+←/→ — секунда, Home/End.\n"
        "Проект (выбор лиц, настройки, исправления) сохраняется рядом с видео как .faceblur.json."),
}

_TABLES = {"ru": _RU}

# English singular template -> Russian forms for 1 / 2-4 / 5+
_PLURALS = {
    "ru": {
        "{n} face card": ("{n} карточка лица", "{n} карточки лица", "{n} карточек лица"),
        "{n} frame": ("{n} кадр", "{n} кадра", "{n} кадров"),
        "{n} part": ("{n} часть", "{n} части", "{n} частей"),
        "{n} sound track": ("{n} звуковая дорожка", "{n} звуковые дорожки", "{n} звуковых дорожек"),
        "{n} removed part is too short to remove without re-encoding: it stays in.": (
            "{n} удалённая часть слишком коротка, чтобы убрать её без перекодирования: она останется.",
            "{n} удалённые части слишком коротки, чтобы убрать их без перекодирования: они останутся.",
            "{n} удалённых частей слишком коротки, чтобы убрать их без перекодирования: они останутся."),
        "{n} of {total} faces will be blurred": ("Размыть {n} лицо из {total}", "Размыть {n} лица из {total}",
                                                "Размыть {n} лиц из {total}"),
        "<b>{n}</b> of {total} faces will be blurred.": ("Размыть <b>{n}</b> лицо из {total}.",
                                                       "Размыть <b>{n}</b> лица из {total}.",
                                                       "Размыть <b>{n}</b> лиц из {total}."),
        "{n} video found.": ("Найдено {n} видео.", "Найдено {n} видео.", "Найдено {n} видео."),
        "{n} video found, but not for sure: check it.": (
            "{n} видео найдено, но не наверняка: проверьте его.",
            "{n} видео найдены, но не наверняка: проверьте их.",
            "{n} видео найдены, но не наверняка: проверьте их."),
        "{n} video could not be found by its sound and was placed by guess: check it.": (
            "{n} видео не найдено по звуку и поставлено наугад: проверьте его.",
            "{n} видео не найдены по звуку и поставлены наугад: проверьте их.",
            "{n} видео не найдены по звуку и поставлены наугад: проверьте их."),
        "{n} video was not found: place it by hand.": (
            "{n} видео не найдено: поставьте его вручную.",
            "{n} видео не найдены: поставьте их вручную.",
            "{n} видео не найдены: поставьте их вручную."),
        "Saved {n} file:": ("Сохранён {n} файл:", "Сохранено {n} файла:", "Сохранено {n} файлов:"),
        "Plus {n} drawn area.": ("Плюс {n} нарисованная область.", "Плюс {n} нарисованные области.",
                                 "Плюс {n} нарисованных областей."),
    },
}
