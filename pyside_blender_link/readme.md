# PySide ↔ Blender Live Link

ارتباط زنده بین یک پنجره‌ی PySide6 و Blender: با حرکت دادن اسلایدر، آبجکت در Blender همان لحظه تغییر می‌کند.

## نحوه‌ی کار
- `blender_server.py` داخل Blender اجرا می‌شود و یک سرور TCP روی `127.0.0.1:5005` باز می‌کند.
- پیام‌ها در یک thread جدا دریافت و در صف گذاشته می‌شوند و با `bpy.app.timers` روی thread اصلی Blender اعمال می‌شوند (چون `bpy` thread-safe نیست).
- `pyside_client.py` یک برنامه‌ی PySide6 مستقل است که مقدار اسلایدرها را به صورت JSON می‌فرستد.

## اجرا
1. Blender را باز کنید، `blender_server.py` را در Text Editor باز کرده و **Run Script** بزنید.
2. در ترمینال:
   ```
   pip install PySide6
   python pyside_client.py
   ```
3. اسلایدرها را حرکت دهید.

## فرمت پیام
```json
{"object": "Cube", "prop": "location", "index": 2, "value": 1.5}
```
