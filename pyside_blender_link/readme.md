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

## هیستوگرام زنده‌ی ویوپورت (Blender 3.0+)
- سرور یک draw handler از نوع `POST_PIXEL` روی ویوپورت 3D ثبت می‌کند. با هر بار redraw شدن ویوپورت، پیکسل‌ها با `gpu` خوانده می‌شوند و هیستوگرام R/G/B/Luma با numpy محاسبه می‌شود.
- نتیجه از همان اتصال TCP به PySide فرستاده و پایین پنجره رسم می‌شود (حالت Log scale قابل تغییر است).
- اگر چند ویوپورت باز باشد، بزرگ‌ترین ویوپورت تحلیل می‌شود.
- تنظیمات در `blender_server.py`: `HISTOGRAM_RATE` (تعداد به‌روزرسانی در ثانیه) و `HISTOGRAM_STEP` (نمونه‌برداری پیکسل‌ها برای سرعت بیشتر).
- چیزی که خوانده می‌شود همان تصویر نهایی ویوپورت است، شامل grid و overlayها. برای هیستوگرام تمیز، Overlays را خاموش کنید.
