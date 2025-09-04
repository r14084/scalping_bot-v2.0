# 🔥 Binance Futures Scalping Bot V2 (EMA + RSI + ATR + AI)

บอทสำหรับเทรดสเกลป์บน Binance Futures แบบเรียลไทม์ (ไทม์เฟรม 5 นาที) ใช้กลยุทธ์ EMA12/EMA21 พร้อมตัวกรองแนวโน้มจาก EMA99, ยืนยันสัญญาณด้วย RSI และกำหนดจุด SL/TP แบบไดนามิกตาม ATR เสริมด้วย AI (Random Forest) เพื่อช่วยตัดสินใจและกำหนดขนาดสัญญา

## 🎯 ไฮไลท์
- ⚡ ทำงานความถี่สูง: อัปเดตรอบละ 5 วินาที (ปรับได้)
- 📈 กลยุทธ์หลัก: EMA12/EMA21 crossover + EMA99 trend bias + RSI + ATR SL/TP
- ✅ ใช้แท่งที่ปิดแล้วเท่านั้น (Closed-candle 5m): ลดสัญญาณหลอกระหว่างแท่งกำลังก่อตัว
- ✅ Strict EMA99 Alignment: Long เฉพาะเมื่อราคาปิดเหนือ EMA99 / Short เฉพาะเมื่อราคาปิดต่ำกว่า EMA99
- 🤖 AI เสริม: วิเคราะห์สัญญาณและปรับขนาดออเดอร์ (0.5x – 1.5x)
- 🛡️ ความเสี่ยง: กำหนด stop-loss, take-profit, trailing stop, daily loss limit
- 🔌 รองรับ Testnet/Live ผ่านตัวแปรแวดล้อม (ไม่ต้องเขียนคีย์ลงไฟล์)

## 📁 โครงสร้างโฟลเดอร์
```
scalp_bot-v2_github/
├── scalp_bot-v2/                 # ซอร์สโค้ดของบอท V2
│   ├── scalp_bot.py              # แกนหลักของบอท
│   ├── scalp_strategy.py         # กลยุทธ์ EMA/RSI/ATR
│   ├── scalp_ai.py               # โมดูล AI (Random Forest)
│   ├── scalp_state.py            # จัดการ state/สถิติ/บันทึก ML
│   ├── scalp_config.py           # คอนฟิก (dataclass + .env)
│   ├── scalp_config.json         # คอนฟิกตัวอย่าง (ปลอดภัย, ไม่ใส่คีย์)
│   ├── scalp_config_live.json    # คอนฟิกลักษณะ live (เว้นคีย์ว่าง)
│   └── models/.gitkeep           # โฟลเดอร์โมเดล (จะสร้าง .pkl ระหว่างรัน)
├── src/
│   ├── binance_client.py         # ตัวห่อ API/WS ของ Binance Futures
│   └── utils.py                  # โหลดคอนฟิกและฟังก์ชันช่วยเหลือ
├── config/
│   └── config.json               # คอนฟิกพื้นฐาน (ตั้งค่า testnet=true)
├── start_scalp_bot_v2.py         # สคริปต์เริ่มบอท
├── requirements.txt              # ไลบรารีที่ต้องใช้
└── .gitignore                    # กันไฟล์อ่อนไหว/ไฟล์รันไทม์ไม่ให้ถูก commit
```

## 🚀 วิธีเริ่มต้น
ต้องการ Python 3.9–3.11 (แนะนำ 3.10/3.11)

1) สร้าง virtualenv และติดตั้งไลบรารี
```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

2) ตั้งค่า API Key/Secret 
- วิธีที่แนะนำ: คัดลอกไฟล์ตัวอย่าง `.env.example` เป็น `.env` แล้วกรอกคีย์ของคุณ (ไฟล์ `.env` ถูก .gitignore ไว้แล้ว)
```
BINANCE_API_KEY=ใส่คีย์ของคุณ
BINANCE_API_SECRET=ใส่ซีเคร็ตของคุณ
BINANCE_TESTNET=true    # true=ทดลอง, false=เงินจริง
```
- หรือแก้ไขไฟล์ `scalp_bot-v2/scalp_config.json` ช่อง `api_key`/`api_secret` (ไม่แนะนำให้ commit)

3) รันบอท (ค่าเริ่มต้น Testnet)
```
python3 start_scalp_bot_v2.py --config scalp_bot-v2/scalp_config.json
```
- โหมด live (ต้องตั้งค่า `BINANCE_TESTNET=false` หรือแก้ในไฟล์คอนฟิก):
```
python3 start_scalp_bot_v2.py --config scalp_bot-v2/scalp_config_live.json
```

4) ดู log
```
mkdir -p logs
# โหมดทดสอบ (config ปกติ)
tail -f logs/scalp_bot_v2.log
# โหมด live (ใช้ไฟล์ config live)
tail -f logs/scalp_bot_v2_live.log
```

### เริ่มใหม่แบบสะอาด (Fresh start)
ต้องการลบ log, state, และข้อมูล ML ก่อนรันใหม่ ใช้คำสั่ง:
```
rm -f logs/*.log scalp_bot-v2/bot_state.json scalp_bot-v2/ml_training_data.pkl scalp_bot-v2/models/scalp_ai_model.pkl
```

## ⚙️ การตั้งค่า (สำคัญ)
- `scalp_bot-v2/scalp_config.json`
  - `trading_pairs`: รายการคู่เทรด เช่น BTCUSDT, ETHUSDT
  - `risk_management`: กำหนด `margin_per_trade_usd`, `leverage`, `daily_loss_limit`
  - `scalping_settings`: EMA/RSI/ATR และพฤติกรรมการออกจากไม้
  - `execution`: ประเภทคำสั่ง (LIMIT/MARKET) และตัวเลือกเสริม
- `config/config.json`
  - ใช้โดยชั้น `src` (โหลดโดย `src/utils.py`) ค่าเริ่มต้นตั้ง `testnet: true`
  - คีย์จริงจะถูก override ด้วยตัวแปรแวดล้อมหรือคอนฟิกของบอท

## 🔐 ความปลอดภัย
- โค้ดนี้ไม่ฝังคีย์ API ใดๆ มาให้ และ `.gitignore` กันไฟล์อ่อนไหวแล้ว (`.env`, logs, .pkl, .db, state ต่างๆ)
- ควรทดสอบบน Testnet ก่อนทุกครั้ง และกำหนด limit การขาดทุนต่อวัน

## 🧠 เกี่ยวกับ AI (เสริม)
- ใช้ Random Forest เพื่อช่วยตัดสินใจ TAKE/SKIP และปรับขนาดสัญญา
- โมเดลเรียนรู้จากผลลัพธ์การเทรดจริง (บันทึกไว้ใน `scalp_bot-v2/models/*.pkl` ระหว่างรัน)

## ⚠️ ข้อควรระวัง
การเทรด Futures มีความเสี่ยงสูง อาจขาดทุนเกินเงินต้นได้ โปรดใช้ด้วยความระมัดระวัง และทดสอบบน Testnet จนมั่นใจก่อนใช้งานเงินจริง
