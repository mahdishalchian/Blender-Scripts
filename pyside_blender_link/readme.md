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

## هیستوگرام (Blender 3.0+)
از منوی **Histogram** در پنجره‌ی PySide منبع را انتخاب کنید:

| منبع | چه چیزی | به‌روزرسانی |
|---|---|---|
| **Camera** | فقط قاب دوربین، بدون Overlay و Gizmo، با Color Management | زنده، با Shading ویوپورت (Solid / Material Preview / EEVEE) |
| **Viewport** | کل ویوپورت همان‌طور که دیده می‌شود (با Overlayها) | زنده |
| **Render (F12)** | خروجی نهایی رندر، بعد از Compositor، با هر انجینی | بعد از هر رندر، و زنده با تغییر Color Management |

- **Camera و Viewport** به صورت off-screen رندر می‌شوند، پس لازم نیست ویوپورت در نمای دوربین باشد. Overlayها فقط برای همان رندر off-screen خاموش می‌شوند.
- **Render (F12)** تصویر Render Result را با Color Management فعلی صحنه می‌خواند. تغییر Exposure، View Transform، Look یا Curves بدون رندر مجدد در هیستوگرام دیده می‌شود. تغییرات صحنه و Compositor بعد از رندر بعدی دیده می‌شوند.
- **Cycles:** API پایتون بلندر به تصویر ویوپورت Cycles دسترسی ندارد. در حالت Rendered با Cycles از **Render (F12)** استفاده کنید.

### تنظیمات (`blender_server.py`)
- `HISTOGRAM_SOURCE`: منبع پیش‌فرض
- `HISTOGRAM_RATE`: حداکثر تعداد به‌روزرسانی زنده در ثانیه
- `RENDER_RESULT_RATE`: حداکثر تعداد به‌روزرسانی Render در ثانیه (هنگام تغییر Color Management)
- `RESOLUTION`: ضلع بزرگ تصویر off-screen
- `HISTOGRAM_STEP`: نمونه‌برداری پیکسل‌ها (عدد بزرگ‌تر = سریع‌تر)
