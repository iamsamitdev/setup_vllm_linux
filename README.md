### 1. ติดตั้ง vLLM ด้วย Docker Compose (สำหรับ Production)

สำหรับ Production บน Linux **"ควรใช้ Docker Container (ผ่าน Docker Compose)"**

#### 1.1 เตรียมเครื่อง (Infrastructure Setup)
สมมติคุณเตรียมเครื่อง Server มาแล้ว (แนะนำ Ubuntu 22.04 LTS) สิ่งแรกที่ต้องทำไม่ใช่ลง Python แต่คือลง **Driver** และ **Docker Runtime**

#### 1.2 ลง NVIDIA Driver (ถ้ายังไม่มี)

สิ่งสำคัญที่สุดบน Linux คือ Driver การ์ดจอ เปิด Terminal แล้วเช็คก่อนว่าเครื่องมองเห็นการ์ดจอไหม
```bash
nvidia-smi
```
> (SMI ย่อมาจาก System Management Interface)

**ถ้าขึ้นตาราง:** แสดงว่า Driver พร้อมแล้ว ไปขั้นตอนที่ 1.3 ได้เลย

```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 535.104.05  Driver Version: 535.104.05    CUDA Version: 12.2     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  Tesla T4            Off  | 00000000:00:04.0 Off |                    0 |
| N/A   34C    P8     9W /  70W |      0MiB / 15109MiB |      0%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+
```

**จุดสังเกต:**
- Driver Version: ต้องมีเลขเวอร์ชันขึ้น (เช่น 535.xx)
- GPU Name: ต้องเห็นชื่อการ์ดจอ (เช่น Tesla T4, RTX 3090, A100)
- Memory-Usage: ต้องเห็นปริมาณแรม (ถ้าขึ้น 0MiB / ... แสดงว่ายังว่างอยู่ พร้อมใช้งาน)

**เช็คว่า "เครื่องนี้มีการ์ดจอเสียบอยู่จริงไหม?" (Hardware Check)**
```bash
lspci | grep -i nvidia
```
- ถ้าเจอ: จะขึ้นชื่อรุ่นการ์ดจอ (เช่น 00:04.0 3D controller: NVIDIA Corporation...) -> แปลว่าฮาร์ดแวร์อยู่ครบ แค่ขาด Driver
- ถ้าเงียบกริบ (ไม่ขึ้นอะไรเลย): -> แปลว่าเครื่องนี้ ไม่มีการ์ดจอ ครับ (ต้องไปเช็คที่หน้า Console ของ Cloud Provider ว่าเลือก Instance ถูกไหม)

**ถ้า Error:** ต้องติดตั้ง Driver ก่อน (สำหรับ Ubuntu):
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y ubuntu-drivers-common
sudo ubuntu-drivers autoinstall
sudo reboot
```
หลังรีบูต กลับมาเช็ค `nvidia-smi` อีกครั้ง

#### 1.3 ลง Docker, Docker Compose และ NVIDIA Container Toolkit (หัวใจสำคัญ) ⭐️ Docker ธรรมดาจะมองไม่เห็น GPU ต้องลง Toolkit นี้เพิ่ม
```bash
# 1. ลง Docker
curl -fsSL https://get.docker.com | sh

# 2. ลง Docker Compose
sudo apt install docker-compose-plugin -y

# 3. ลง NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
  && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 4. Config Docker ให้รู้จัก GPU
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```
หลังติดตั้งเสร็จ ลองรันคำสั่งนี้ดู
```bash
docker --version
docker compose version
```

#### 1.4 สร้าง Production Stack (Docker Compose)
สร้างโฟลเดอร์สำหรับโปรเจกต์นี้ เช่น /opt/ai-stack แล้วสร้างไฟล์ docker-compose.yml
```bash
mkdir -p /opt/ai-stack/qdrant_data
mkdir -p /opt/ai-stack/hf_cache
cd /opt/ai-stack
nano docker-compose.yml
```

⚠️ **ข้อควรระวังระดับ Critical: การแย่ง VRAM**
ดยปกติ vLLM จะถูกตั้งค่าให้จอง **VRAM** ไป **90%** `(--gpu-memory-utilization 0.9)` โดยอัตโนมัติ ถ้าคุณใส่ **TEI** เข้าไปดื้อๆ ใน GPU ใบเดียวกัน **TEI จะ Crash ทันทีเพราะไม่มีแรมเหลือให้ใช้**

**สิ่งที่ปรับแก้ให้ใน Config ด้านล่าง:**

1. ลดโควต้า vLLM: ลด gpu-memory-utilization ของ vLLM เหลือ 0.6 (60%) หรือ 0.7 เพื่อเหลือที่ว่างให้ TEI วิ่งได้ (ปรับขึ้นลงได้ตามขนาดโมเดล)
2. เพิ่ม Service embeddings: ใช้ Image ghcr.io/huggingface/text-embeddings-inference:gpu-latest ซึ่งเป็นตัวที่เร็วที่สุดในตลาดตอนนี้ (เขียนด้วย Rust)
3. Shared Volume: ใช้โฟลเดอร์ Cache เดียวกันเพื่อประหยัดพื้นที่

คัดลอกโค้ดนี้ไปวางในไฟล์ docker-compose.yml

```yaml
networks:
  ai-network:
    driver: bridge

services:
  # ----------------------------------------
  # Service 1: Qdrant Vector DB
  # ----------------------------------------
  qdrant:
    image: qdrant/qdrant:latest
    container_name: qdrant-prod
    restart: always
    ports:
      - "6333:6333"
    volumes:
      - ./qdrant_data:/qdrant/storage:z
    environment:
      - QDRANT__SERVICE__API_KEY=ca0a9feebc24ee1915d7bc1b585627efb9bb30ffebfd34ea8a352522d250614b
    networks:
      - ai-network

  # ----------------------------------------
  # Service 2: vLLM Inference Engine (LLM Model)
  # ----------------------------------------
  vllm:
    image: vllm/vllm-openai:latest
    container_name: vllm-prod
    restart: always
    runtime: nvidia
    ipc: host
    environment:
      - HUGGING_FACE_HUB_TOKEN=your_hf_token
    volumes:
      - ./hf_cache:/root/.cache/huggingface
    ports:
      - "8000:8000"
    command: >
      --model Qwen/Qwen3-32B-AWQ
      --gpu-memory-utilization 0.60
      --max-model-len 32768
      --dtype auto
      --api-key 8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    networks:
      - ai-network

  # ----------------------------------------
  # Service 3: Text Embeddings Inference (Embedding Model)
  # ----------------------------------------
  embeddings:
    image: ghcr.io/huggingface/text-embeddings-inference:89-1.8
    container_name: tei-prod
    restart: always
    runtime: nvidia
    volumes:
      - ./hf_cache:/data # ใช้ Cache ร่วมกัน (Mount ไปที่ /data สำหรับ TEI)
    ports:
      - "8081:80" # Map Port 80 ภายใน ออกมาเป็น 8081 ภายนอก
    command: >
      --model-id BAAI/bge-m3
      --auto-truncate
      --max-client-batch-size 64
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    networks:
      - ai-network
```
💡 **อธิบายจุดที่ปรับแก้**

**1. การตั้งค่า vLLM** (`--gpu-memory-utilization 0.75`)
- **สำคัญมาก:** บรรทัดนี้สั่งให้ vLLM จองที่แค่ 60% ของการ์ดจอ
- **ทำไม:** เพื่อเหลือพื้นที่อีก 40% ให้ Service `embeddings` และ OS ใช้งาน
- **การจูน:** หากรันแล้ว TEI แจ้งว่า Out of Memory ให้ลดเลขนี้ลงอีก (เช่น 0.5) แต่ถ้าโมเดล LLM คุณใหญ่มาก (เช่น 32B) คุณอาจต้องยอมลด Context Length แทน หรือแยกการ์ดจอ

**2. Service** `embeddings`
- **Image:** ใช้ `ghcr.io/huggingface/text-embeddings-inference:89-1.8` (เลข 89 ใน Tag ย่อมาจาก Compute Capability 8.9 ซึ่งเป็นรหัสประจำตัวของชิปตระกูล Ada Lovelace ครับ การใช้ Image นี้จะทำให้ Code รีดประสิทธิภาพของ RTX 6000 Ada ออกมาได้สูงสุด)
- **Port:** ตั้งไว้ที่ `8081` (เพื่อไม่ให้ชนกับ vLLM ที่ใช้ 8000)
- **Command:**
    - `--model-id BAAI/bge-m3`: โมเดลตัวเทพที่คุณสนใจ (รองรับ Multi-lingual ดีมาก)
    - `--auto-truncate`: ป้องกัน Error หากส่งข้อความยาวเกิน Context Limit ของโมเดล
    - `--max-client-batch-size 64`: เพิ่มประสิทธิภาพการประมวลผลแบบกลุ่ม (Batch)

**3. Network**
- ตอนนี้ทั้ง 3 ตัว (qdrant, vllm, embeddings) อยู่ในวง `ai-network` เดียวกัน
- เวลาเขียนโค้ด Python ใน Container อื่นที่อยู่ในวงเดียวกัน สามารถเรียกหากันได้ด้วยชื่อ Service:
    - vLLM: `http://vllm:8000/v1`
    - Embeddings: `http://embeddings:80` (หรือถ้าเรียกจากข้างนอกใช้ localhost:8081)
    - Qdrant: `http://qdrant:6333`

#### 1.5 สั่งรันและดูแลรักษา
รันคำสั่งนี้ในโฟลเดอร์ที่มีไฟล์ docker-compose.yml
```bash
docker compose up -d
```
คำสั่งนี้จะดาวน์โหลด Image ที่จำเป็นทั้งหมด (อาจใช้เวลาสักครู่) แล้วสตาร์ท Container ทั้งหมดขึ้นมา

#### 1.6 ตรวจสอบสถานะ
เช็คสถานะ Container ว่ารันอยู่ไหม เช็ค Log (สำคัญเวลา Debug):
```bash
docker compose logs -f vllm
```
รอจนกว่าจะขึ้นว่า Uvicorn running on http://0.0.0.0:8000

#### 1.7 เรียกใช้งาน API
หลังจากรันคำสั่ง `vllm serve` แล้ว vLLM จะรอรับคำขอที่พอร์ต 8000 โดยค่าเริ่มต้น คุณสามารถทดสอบ API ได้ด้วยคำสั่ง curl ดังนี้:

- `/v1/chat/completions:` ใช้สำหรับ "สนทนา" (Chatbot) -> แนะนำตัวนี้
- `/v1/completions:` ใช้สำหรับ "เติมคำ" (Text Completion)

**ตัวอย่างการเรียกใช้งานแบบ Chat Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://127.0.0.1:8000/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer 8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c" \
     -d '{
            "model": "Qwen/Qwen3-32B-AWQ",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain quantum computing in one sentence."}
            ],
            "max_tokens": 1024,
            "temperature": 0.7
         }'
```
สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json"; "Authorization" = "Bearer 8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c" }
$body = @{
    model = "Qwen/Qwen3-32B-AWQ"
    messages = @(
        @{ role = "system"; content = "You are a helpful assistant." }
        @{ role = "user"; content = "Explain quantum computing in one sentence." }
    )
    max_tokens = 1024
    temperature = 0.7
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://127.0.0.1:8000/v1/chat/completions" -H "Content-Type: application/json" -H "Authorization: Bearer 8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c" -d "{\"model\": \"Qwen/Qwen3-32B-AWQ\", \"messages\": [{\"role\": \"system\", \"content\": \"You are a helpful assistant.\"}, {\"role\": \"user\", \"content\": \"Explain quantum computing in one sentence.\"}], \"max_tokens\": 1024, \"temperature\": 0.7}"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://127.0.0.1:8000/v1/chat/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen3-32B-AWQ",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
    "max_tokens": 1024,
    "temperature": 0.7
}
```

หรือเรียกผ่านหน้า documentation ที่ `http://127.0.0.1:8000/docs`
