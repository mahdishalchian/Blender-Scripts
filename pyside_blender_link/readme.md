# PySide ↔ Blender Live Link + Color Grading Scopes

ارتباط زنده بین PySide6 و Blender:
- با اسلایدرهای PySide آبجکت‌ها در Blender همان لحظه تغییر می‌کنند.
- ابزارهای اندازه‌گیری رنگ (Scopes) به صورت زنده از تصویر Blender نمایش داده می‌شوند.

## اجرا
1. در Blender (3.0+) فایل `blender_server.py` را در Text Editor باز کنید و **Run Script** بزنید.
2. در ترمینال (در همین پوشه):
   ```
   pip install PySide6 numpy
   python pyside_client.py
   ```

## فایل‌ها
| فایل | کار |
|---|---|
| `blender_server.py` | داخل Blender: سرور TCP، اعمال تغییرات، گرفتن تصویر و ارسال آن |
| `pyside_client.py` | پنجره‌ی اصلی، اتصال، پنل Object |
| `scopes.py` | محاسبه (numpy) و نمایش همه‌ی Scopeها |

## Scopeها
همه‌ی پنل‌ها قابل جابجایی، چسباندن کنار هم، شناور کردن و بستن هستند. منوی **View** پنل‌های بسته‌شده را برمی‌گرداند، و چیدمان ذخیره می‌شود.

| پنل | کاربرد |
|---|---|
| **Preview** (وسط) | تصویر با حالت‌های Normal / **Clipping** (قرمز = سوخته، آبی = له‌شده، با آستانه‌ی قابل تنظیم) / **False Color** (باندهای نوردهی) / Luma. **کلیک = Pixel Probe**: مقدار RGB، Luma، Hue، Sat و Hex (میانگین ۳×۳). کلیک راست Probe را پاک می‌کند |
| **Histogram** | RGB / Luma / Parade، مقیاس Log، درصد Clipping در دو گوشه |
| **Waveform** | Luma / RGB / Parade. روشنایی (عمودی) بر حسب مکان افقی در تصویر |
| **RGB Parade** | Waveform سه کانال کنار هم، برای بالانس سفیدی |
| **Vectorscope** | Hue (زاویه) و Saturation (فاصله از مرکز)، مربع‌های هدف ۷۵٪، برچسب ۱۰۰٪، **خط پوست**، Zoom تا ۴× |
| **Statistics** | Min، Max، Mean و Median (به درصد) و Clipping دقیق (۰ و ۲۵۵) برای Luma و هر کانال |

نقطه‌ی Probe روی همه‌ی Scopeها هم علامت می‌خورد: Histogram، Waveform، Parade و Vectorscope.

مقادیر display-referred هستند: همان چیزی که می‌بینید، بعد از View Transform، Look، Exposure و Curves. Luma با ضرایب Rec.709 حساب می‌شود.

## منبع تصویر (نوار بالا)
| منبع | چه چیزی | به‌روزرسانی |
|---|---|---|
| **Camera** | فقط قاب دوربین، بدون Overlay و Gizmo | زنده، با Shading ویوپورت (Solid / Material Preview / EEVEE) |
| **Viewport** | کل ویوپورت همان‌طور که دیده می‌شود | زنده |
| **Render (F12)** | خروجی نهایی رندر، بعد از Compositor، با هر انجینی | بعد از هر رندر، و زنده با تغییر Color Management |

- Camera و Viewport به صورت off-screen رندر می‌شوند. لازم نیست ویوپورت در نمای دوربین باشد.
- **Cycles:** API پایتون بلندر به تصویر ویوپورت Cycles دسترسی ندارد. در حالت Rendered با Cycles از **Render (F12)** استفاده کنید.

## نحوه‌ی کار
- Blender فقط یک تصویر کوچک (حداکثر ۵۱۲ پیکسل، RGB8، باینری) می‌فرستد.
- همه‌ی Scopeها در PySide با numpy حساب می‌شوند، پس Blender کند نمی‌شود.
- دستورها با `bpy.app.timers` روی thread اصلی Blender اجرا می‌شوند.

## تنظیمات (`blender_server.py`)
- `HISTOGRAM_SOURCE`: منبع پیش‌فرض
- `HISTOGRAM_RATE`: حداکثر تعداد فریم زنده در ثانیه
- `RENDER_RESULT_RATE`: حداکثر تعداد به‌روزرسانی Render در ثانیه
- `RESOLUTION`: ضلع بزرگ تصویر ارسالی
