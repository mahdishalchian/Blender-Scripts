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

## هیستوگرام زنده (Blender 3.0+)
از منوی **Histogram** در پنجره‌ی PySide منبع را انتخاب کنید:

### Camera (پیش‌فرض، مناسب اصلاح رنگ)
فقط قاب دوربین صحنه، بدون Overlay و Gizmo و UI، با Color Management کامل (View Transform، Look، Exposure، Gamma، Curves).
- **Solid / Material Preview / Rendered با EEVEE یا Workbench:** نمای دوربین به صورت off-screen و زنده رندر می‌شود. لازم نیست ویوپورت در نمای دوربین باشد، و Overlayها فقط برای همان رندر off-screen خاموش می‌شوند.
- **Rendered با Cycles:** API پایتون بلندر به تصویر ویوپورت Cycles دسترسی ندارد. برای همین هیستوگرام از **آخرین رندر F12** (Render Result) گرفته می‌شود. بعد از هر رندر، و به صورت زنده هنگام تغییر تنظیمات Color Management، به‌روز می‌شود (بدون رندر مجدد).

### Viewport
کل ویوپورت اصلی همان‌طور که دیده می‌شود (با Overlayها). برای Rendered با Cycles در دسترس نیست.

### تنظیمات (`blender_server.py`)
- `HISTOGRAM_RATE`: حداکثر تعداد به‌روزرسانی در ثانیه
- `RESOLUTION`: ضلع بزرگ تصویر off-screen برای محاسبه‌ی هیستوگرام
- `HISTOGRAM_STEP`: نمونه‌برداری پیکسل‌ها (عدد بزرگ‌تر = سریع‌تر)
- اگر چند ویوپورت باز باشد، تنظیمات Shading بزرگ‌ترین ویوپورت استفاده می‌شود.
