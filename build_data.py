"""Build data.txt from facts about Udit.   Usage: python build_data.py

WARNING: this overwrites data.txt. Edit the facts here, not in data.txt.

Facts come from https://uditmaurya-dev.vercel.app/ and the public repositories
at https://github.com/udit1567 (collected December 2026).

Each answer is written with several question wordings, so the model learns the
fact and not just one exact question. One wording of some questions is kept for
the END of the file, which train.py holds out for validation.
"""

import random
from pathlib import Path

PROFILE_REPEATS = 3  # how often each question about Udit appears in the file

# (question wordings, answer). The LAST wording may be held out for validation.
PROFILE = [
    (["Who is Udit?", "Who is Udit Maurya?", "Tell me about Udit.", "Introduce Udit."],
     "Udit Maurya is a Software and ML Engineer from Varanasi, India."),
    (["Where does Udit live?", "Where is Udit based?", "Which city is Udit from?", "What is the location of Udit?"],
     "Udit lives in Varanasi, Uttar Pradesh, India."),
    (["Where does Udit work?", "Which company does Udit work for?", "What is the job of Udit?", "Who employs Udit?"],
     "Udit works at CopperPilot as a Software Engineering Intern."),
    (["What does Udit do at CopperPilot?", "What is the role of Udit at CopperPilot?", "What does Udit build at CopperPilot?", "Describe the work of Udit at CopperPilot."],
     "Udit builds benchmarking and evaluation systems for AI agents that design PCBs."),
    (["When did Udit join CopperPilot?", "When did Udit start at CopperPilot?", "Since when does Udit work at CopperPilot?"],
     "Udit joined CopperPilot in June 2026."),
    (["What is CopperPilot?", "What does CopperPilot make?", "Tell me about CopperPilot."],
     "CopperPilot makes an AI agent for electronics and PCB design."),
    (["Where is CopperPilot?", "Where is CopperPilot located?", "Which city is CopperPilot in?"],
     "CopperPilot is in Houston, Texas, USA."),
    (["How does Udit test AI agents?", "How does the benchmarking framework work?", "How are the AI agents evaluated?"],
     "Each case runs on a real PCB project, and the output is compared to a reference project."),
    (["How are the agents scored?", "How does the scoring work at CopperPilot?", "What scores the AI agents?"],
     "The scoring combines deterministic JavaScript checks with LLM-based scoring."),
    (["What do the evaluation reports show?", "What is in the evaluation reports?", "What do the reports cover?"],
     "The reports cover scores, tool usage, token usage and timeouts."),
    (["What does Udit study?", "What is the education of Udit?", "What degrees is Udit doing?", "Which subjects does Udit study?"],
     "Udit studies Data Science at IIT Madras and Electronics and Communication Engineering at MMMUT."),
    (["Where does Udit study?", "Which universities does Udit attend?", "Where is Udit a student?", "Which colleges does Udit go to?"],
     "Udit studies at IIT Madras and at MMMUT Gorakhpur."),
    (["What does Udit study at IIT Madras?", "What is the degree of Udit at IIT Madras?", "Which degree is Udit doing at IIT Madras?"],
     "At IIT Madras, Udit is doing a B.S. in Data Science and Applications."),
    (["What does Udit study at MMMUT?", "What is the degree of Udit at MMMUT?", "Which degree is Udit doing at MMMUT?"],
     "At MMMUT, Udit is doing a B.Tech in Electronics and Communication Engineering with IoT."),
    (["What is the CGPA of Udit at IIT Madras?", "What is the IIT Madras CGPA of Udit?", "How is Udit scoring at IIT Madras?"],
     "The CGPA of Udit at IIT Madras is 8.37."),
    (["What is the CGPA of Udit at MMMUT?", "What is the MMMUT CGPA of Udit?", "How is Udit scoring at MMMUT?"],
     "The CGPA of Udit at MMMUT is 8.98."),
    (["When will Udit graduate?", "When does Udit finish college?", "In which year does Udit graduate?"],
     "Udit started both degrees in 2023 and will finish in 2027."),
    (["What is MMMUT?", "What does MMMUT stand for?", "What is the full name of MMMUT?"],
     "MMMUT is Madan Mohan Malaviya University of Technology in Gorakhpur."),
    (["Which programming languages does Udit know?", "What languages does Udit code in?", "Which languages does Udit use?", "What are the coding languages of Udit?"],
     "Udit codes in Python, JavaScript, TypeScript, SQL, Java and C."),
    (["Which ML tools does Udit use?", "What does Udit use for machine learning?", "Which ML libraries does Udit know?", "What is the ML stack of Udit?"],
     "For machine learning, Udit uses PyTorch, scikit-learn, LightGBM and XGBoost."),
    (["What does Udit use for the backend?", "Which backend tools does Udit know?", "What is the backend stack of Udit?"],
     "For the backend, Udit uses Flask, FastAPI, Node.js, SQLAlchemy, Celery and Redis."),
    (["What does Udit use for the frontend?", "Which frontend tools does Udit know?", "What is the frontend stack of Udit?"],
     "For the frontend, Udit uses Vue.js and Next.js."),
    (["Which databases does Udit use?", "What databases does Udit know?", "What does Udit use to store data?"],
     "Udit uses SQLite, MySQL and PostgreSQL."),
    (["What does Udit use for computer vision?", "Which vision tools does Udit know?", "What is the vision stack of Udit?"],
     "For computer vision, Udit uses YOLO and OpenCV."),
    (["What does Udit use for audio?", "Which audio tools does Udit know?", "What is the audio stack of Udit?"],
     "For audio, Udit uses Librosa and torchaudio."),
    (["What does Udit use to run local LLMs?", "Which LLM tools does Udit use?", "How does Udit run language models?"],
     "Udit runs local language models with Ollama, LangChain and LangGraph."),
    (["Which developer tools does Udit use?", "What tools does Udit work with?", "What is in the toolbox of Udit?"],
     "Udit works with Git, Docker, Linux and Jupyter."),
    (["Which boards does Udit use?", "What hardware does Udit work with?", "Which microcontrollers does Udit use?"],
     "Udit works with ESP32, ESP8266, Arduino and Raspberry Pi Pico boards."),
    (["What does Udit like?", "What are the interests of Udit?", "What is Udit interested in?"],
     "Udit likes working where software, machine learning and hardware meet."),
    (["What is Edge AI to Udit?", "Why does Udit like Edge AI?", "What does Udit think about Edge AI?"],
     "Udit wants to take models out of notebooks and run them reliably on real devices."),
    (["How does Udit make models small?", "How does Udit optimize models?", "How does Udit speed up models?"],
     "Udit optimizes models with quantization, pruning and latency tuning."),
    (["How much hardware experience does Udit have?", "How long has Udit worked with electronics?", "Is Udit experienced with hardware?"],
     "Udit has more than 6 years of experience with embedded and edge systems."),
    (["What is circuit_forge?", "Tell me about circuit_forge.", "What does circuit_forge do?", "Describe circuit_forge."],
     "circuit_forge is a community run by Udit around AI-powered hardware and robotics."),
    (["How many followers does circuit_forge have?", "How big is circuit_forge?", "How large is the circuit_forge community?"],
     "circuit_forge has more than 23,000 followers on Instagram."),
    (["When did Udit start circuit_forge?", "When was circuit_forge started?", "How old is circuit_forge?"],
     "Udit started circuit_forge in 2023."),
    (["What did Udit win?", "Did Udit win any prize?", "What are the achievements of Udit?", "Which award does Udit have?"],
     "Udit secured 2nd rank in IOMATIC 2025 at IIT BHU Technex."),
    (["Is Udit open to work?", "Can I hire Udit?", "Is Udit looking for a job?", "What roles is Udit open to?"],
     "Udit is open to internships and full-time roles in software and ML."),
    (["What is the GitHub username of Udit?", "What is the GitHub of Udit?", "Where is the code of Udit?"],
     "The GitHub username of Udit is udit1567."),
    (["How many repositories does Udit have?", "How many GitHub repos does Udit have?", "How many public repos does Udit have?"],
     "In December 2026, Udit had 45 public repositories on GitHub."),
    (["What is the most popular repo of Udit?", "Which repo of Udit has the most stars?", "What is the top repository of Udit?"],
     "The most popular repo is Circuit_forge, with 278 stars in December 2026."),
    (["What does Udit build?", "What kind of projects does Udit make?", "What sort of things does Udit create?"],
     "Udit builds full-stack apps, deep learning models, AI agents and IoT devices."),
    (["Which web apps did Udit build?", "What are the web projects of Udit?", "Name some web apps by Udit."],
     "Udit built SmartHive V2, Placement Portal, Household Services and a Hospital Management System."),
    (["Which ML projects did Udit build?", "What are the ML projects of Udit?", "Name some ML projects by Udit."],
     "Udit built Music Genre Classification, Cinema Audience Forecasting and Brain Tumor Detection."),
    (["Which LLM projects did Udit build?", "What are the LLM projects of Udit?", "Name some LLM projects by Udit."],
     "Udit built Corrective RAG Tutor, OllamaChain, Physics GPT and Gemma Chat."),
    (["Which hardware projects did Udit build?", "What are the hardware projects of Udit?", "Name some hardware projects by Udit."],
     "Udit built Air Mouse, Spider Bot, Gyro Gamepad, a pocket ECG and a flight radar."),
]

# name: (what it is, tools it uses, more facts)
PROJECTS = {
    "SmartHive V2": ("a full-stack IoT monitoring platform with live sensors and YOLOv8 detection",
        "Vue 3, Flask, SQLAlchemy, JWT, YOLOv8 and Docker", [
        "SmartHive V2 streams eight live sensor channels, named D1 to D8.",
        "The sensors of SmartHive V2 measure temperature, humidity, soil moisture, air quality and gas.",
        "The dashboard of SmartHive V2 has value, gauge and chart widgets.",
        "In SmartHive V2, each device has its own token, and browsers log in with JWT.",
        "SmartHive V2 detects leaf disease from a photo or a live stream.",
        "SmartHive V2 finds objects on webcams, uploaded images and camera URLs.",
        "SmartHive V2 loads its vision models only when needed to save memory.",
        "SmartHive V2 is deployed on Render."]),
    "SmartHive": ("the first version of the IoT farm monitoring and surveillance system",
        "Flask, React, SQLite, YOLOv8, ESP32 and ESP32-CAM", [
        "SmartHive measures soil moisture with an ESP-12F board powered by a solar panel.",
        "SmartHive measures air quality with an MQ-135 sensor.",
        "SmartHive measures temperature and humidity with a DHT11 sensor.",
        "In SmartHive, each user can only see their own data.",
        "SmartHive came before SmartHive V2."]),
    "Placement Portal": ("a campus recruitment platform for admins, companies and students",
        "Flask, Vue.js, SQLite, Redis, Celery and Bootstrap", [
        "In Placement Portal, admins approve companies and placement drives.",
        "In Placement Portal, companies create drives and manage applications.",
        "In Placement Portal, students apply for drives and track their status.",
        "Placement Portal replaces spreadsheets and emails.",
        "Placement Portal uses Redis to cut repeated database reads.",
        "Placement Portal uses Celery for scheduled jobs and MailHog to test emails."]),
    "Household Services": ("a home services platform for admins, professionals and customers",
        "Flask, Jinja2, Bootstrap and SQLite", [
        "In Household Services, customers book services and write requests.",
        "In Household Services, professionals accept or reject requests.",
        "In Household Services, admins set base prices and approve professionals.",
        "In Household Services, admins can block users for fraud or poor reviews."]),
    "Hospital Management System": ("a web app for admins, doctors and patients",
        "Flask, Vue.js and Celery", [
        "Hospital Management System manages patients, doctors, appointments and treatments.",
        "Hospital Management System helps hospitals avoid scheduling conflicts.",
        "Hospital Management System keeps track of patient history."]),
    "Corrective RAG Tutor": ("a tutor that grades its own sources and falls back to web search",
        "FastAPI, LangGraph, ChromaDB, Ollama and Next.js", [
        "Corrective RAG Tutor first retrieves the top 4 chunks from PDF textbooks.",
        "In Corrective RAG Tutor, a local LLM judge scores each chunk.",
        "In Corrective RAG Tutor, a score above 0.7 means the chunk is relevant.",
        "In Corrective RAG Tutor, a score below 0.3 means the chunk is irrelevant.",
        "When the chunks are not good enough, Corrective RAG Tutor searches the web with Tavily.",
        "Corrective RAG Tutor filters the text sentence by sentence before it answers.",
        "Corrective RAG Tutor runs the gemma3 4b model on the local machine."]),
    "OllamaChain": ("a desktop chat app that runs language models locally",
        "Electron, LangChain.js, Node.js and Ollama", [
        "OllamaChain is private, because chats never leave the computer.",
        "OllamaChain can download new models from inside the app.",
        "OllamaChain lets the user change the system prompt.",
        "OllamaChain saves the chat history on the computer.",
        "OllamaChain shows markdown and highlighted code."]),
    "Gemma Chat": ("a small web chatbot that runs the gemma3 model locally",
        "FastAPI, LangGraph, LangChain and Ollama", [
        "Gemma Chat remembers the messages of a conversation.",
        "Gemma Chat streams its answers to the browser."]),
    "Data Analyst Bot": ("a Telegram bot that answers data analysis questions with an LLM agent",
        "FastAPI, pandas, NumPy and the Telegram Bot API", [
        "Data Analyst Bot writes and runs Python code to find the answer.",
        "Data Analyst Bot replies with one JSON object.",
        "Data Analyst Bot keeps a public log of every step.",
        "Udit built Data Analyst Bot for the Tools in Data Science course at IIT Madras."]),
    "Physics GPT": ("a decoder-only Transformer that answers Class 11 physics questions",
        "PyTorch and FastAPI", [
        "Physics GPT covers the chapter Motion in a Plane.",
        "Physics GPT has 6 layers and 8 attention heads.",
        "Physics GPT knows about vectors, projectile motion and circular motion.",
        "Physics GPT has its own tokenizer and vocabulary."]),
    "Micro LLM": ("a small GPT-style language model that learns about Udit",
        "Python and PyTorch", [
        "Micro LLM predicts one character at a time.",
        "Micro LLM has 4 decoder blocks and 4 attention heads.",
        "Micro LLM uses a causal mask, so it cannot see future characters."]),
    "Music Genre Classification": ("a classifier that sorts noisy 30-second songs into 10 genres",
        "PyTorch, LightGBM, Librosa, torchaudio and Gradio", [
        "The genres of Music Genre Classification are blues, classical, country, disco, hiphop, jazz, metal, pop, reggae and rock.",
        "The best model of Music Genre Classification is an Audio Spectrogram Transformer with 93 percent accuracy.",
        "In Music Genre Classification, LightGBM and the CNN-BiLSTM both reached about 90 percent.",
        "Music Genre Classification mixes vocals, drums and bass from different songs to train.",
        "Music Genre Classification adds noise from the ESC-50 dataset.",
        "Music Genre Classification turns audio into Mel-spectrograms with 128 bands.",
        "Music Genre Classification runs on Hugging Face Spaces."]),
    "Cinema Audience Forecasting": ("a time-series project that predicts daily cinema audiences",
        "Python, LightGBM, XGBoost and pandas", [
        "The best model of Cinema Audience Forecasting is a tuned LightGBM with a score of 0.494.",
        "In Cinema Audience Forecasting, XGBoost scored 0.491, Ridge 0.485 and Random Forest 0.453.",
        "Cinema Audience Forecasting merges the BookNow and CinePOS booking systems.",
        "Cinema Audience Forecasting uses lag features from 1 to 21 days.",
        "Cinema Audience Forecasting found that audiences peak on Saturdays and Sundays.",
        "Cinema Audience Forecasting uses an Indian holiday indicator.",
        "Cinema Audience Forecasting predicts one day, adds it to the history and repeats."]),
    "Age and Gender Prediction": ("a network that predicts age and gender from face images",
        "PyTorch and ResNet18", [
        "Age and Gender Prediction learns two tasks with one shared network.",
        "In Age and Gender Prediction, the CNN trained from scratch scored 0.509.",
        "In Age and Gender Prediction, the fine-tuned ResNet18 scored 0.8111.",
        "Age and Gender Prediction shows that transfer learning helps a lot.",
        "Age and Gender Prediction first trains the new heads and then the whole network."]),
    "Protein Structure Prediction": ("a model that predicts the secondary structure of proteins",
        "PyTorch, a BiRNN and a BiGRU", [
        "Protein Structure Prediction labels every residue of an amino-acid sequence.",
        "In Protein Structure Prediction, the BiRNN scored 0.449.",
        "In Protein Structure Prediction, the BiGRU scored 0.470 and was the best model.",
        "Protein Structure Prediction predicts eight classes, such as helix, strand and turn."]),
    "Brain Tumor Detection": ("a CNN that classifies brain MRI scans into four classes",
        "PyTorch, Flask and TensorBoard", [
        "The classes of Brain Tumor Detection are glioma, meningioma, pituitary tumor and no tumor.",
        "Brain Tumor Detection has three convolutional layers.",
        "Brain Tumor Detection resizes the images to 224 by 224 pixels.",
        "In Brain Tumor Detection, users upload an MRI image on a web page."]),
    "Spam Email Detection": ("a classifier that finds spam emails", "Python and scikit-learn", [
        "Spam Email Detection turns the text into numbers with a vectorizer.",
        "Spam Email Detection has a simple web page."]),
    "Penguin Prediction": ("a small neural network that predicts the species of a penguin", "PyTorch", [
        "Penguin Prediction was built to learn neural networks from scratch.",
        "In Penguin Prediction, users fill in a web form."]),
    "Car Price Prediction": ("an API that predicts the price of used cars",
        "FastAPI, Redis, Docker, Prometheus and Grafana", [
        "Car Price Prediction uses the company, year, fuel type and kilometers driven.",
        "Car Price Prediction is protected by JWT login and API keys.",
        "Car Price Prediction uses Redis to answer repeated requests faster.",
        "Car Price Prediction is monitored with Prometheus and Grafana."]),
    "Number Plate Recognition": ("a system that reads number plates from live video",
        "YOLO, EasyOCR, OpenCV, Flask and SQLite", [
        "Number Plate Recognition finds the plate with YOLO and reads it with EasyOCR.",
        "Number Plate Recognition logs when vehicles enter and exit.",
        "Number Plate Recognition shows the live video on a web dashboard."]),
    "Phone Detector": ("a camera monitor that sends a Telegram alert when it sees a mobile phone",
        "YOLO, OpenCV and the Telegram Bot API", [
        "Phone Detector waits for several frames in a row to avoid false alerts.",
        "Phone Detector sends the image with a box around the phone.",
        "Phone Detector sends alerts in the background, so the video stays fast."]),
    "Intrusion Detection": ("an edge AI system that detects people and sends Telegram alerts",
        "Python, a camera and the Arduino UNO Q", [
        "Intrusion Detection runs on the device without the cloud.",
        "Intrusion Detection has a web page to change the confidence threshold."]),
    "Sense to Act": ("a system where hand gestures control real hardware",
        "Python, computer vision and the Arduino UNO Q", [
        "In Sense to Act, a thumbs up turns the relay on.",
        "In Sense to Act, a thumbs down turns the relay off.",
        "Sense to Act reacts to events instead of polling."]),
    "Environmental Monitoring": ("a gas and weather monitor with a live web dashboard",
        "Arduino, Python, WebSockets and gas sensors", [
        "Environmental Monitoring measures carbon dioxide with an MQ135 sensor.",
        "Environmental Monitoring measures smoke, LPG and carbon monoxide with an MQ2 sensor.",
        "Environmental Monitoring measures temperature and pressure with a BMP280 sensor.",
        "Environmental Monitoring runs fully on the local device."]),
    "Air Mouse": ("a wireless mouse that moves the cursor when you move your hand",
        "an ESP32, an MPU6050 motion sensor and Bluetooth", [
        "The first Air Mouse used two ESP-01 modules and a Raspberry Pi Pico.",
        "The second Air Mouse uses one ESP32 with Bluetooth Low Energy.",
        "Air Mouse has buttons for left click, right click and scrolling.",
        "Air Mouse uses a moving average filter to reduce jitter."]),
    "Gyro Gamepad": ("a wireless motion-controlled gamepad",
        "an Arduino Nano, an MPU6050, ESP-01 modules and a Raspberry Pi Pico", [
        "Gyro Gamepad has a response time of about 10 milliseconds.",
        "Gyro Gamepad has a joystick, four buttons and a motion sensor.",
        "In Gyro Gamepad, the Raspberry Pi Pico acts as a USB game controller."]),
    "Spider Bot": ("a four-legged walking robot with live video",
        "an Arduino Nano, an ESP32-CAM and 12 servo motors", [
        "Spider Bot has three servo motors in each leg.",
        "Spider Bot is controlled from a phone or a PC over Wi-Fi.",
        "Spider Bot streams live video from its ESP32-CAM."]),
    "OLED Studio": ("a web page on an ESP32 that controls a small OLED screen",
        "an ESP32, an SSD1306 display and WebSockets", [
        "In OLED Studio, users draw, write text and upload images.",
        "OLED Studio turns images into black and white with dithering.",
        "OLED Studio works in the browser without extra software."]),
    "Pico Oscilloscope": ("a two-channel oscilloscope that shows signals on a phone",
        "a Raspberry Pi Pico and the Scoppy app", [
        "Pico Oscilloscope connects to an Android phone with an OTG adapter."]),
    "Image Compressor": ("a web tool that compresses images with PCA", "FastAPI, NumPy and Pillow", [
        "In Image Compressor, the user chooses how much variance to keep."]),
    "MLOps Task": ("a reproducible batch job that makes trading signals from a rolling mean",
        "Python and Docker", [
        "MLOps Task writes its metrics to a JSON file."]),
    "Task App": ("an Android app for managing tasks", "Kotlin", [
        "Tasks in Task App have low, medium or high priority."]),
    "PDSA": ("a collection of data structures and algorithms", "Python", [
        "PDSA has linked lists, stacks, queues and graphs.",
        "PDSA has binary search, merge sort and quick sort."]),
}

OTHER_FACTS = [
    "The Circuit_forge repo has hardware and edge AI builds, from a pocket ECG to a spider bot.",
    "Udit made a flight radar, a digital electricity meter and an acoustic levitation project.",
    "Udit made a door lock with face recognition and another door lock with RFID and attendance.",
    "Udit made a solar energy monitoring system and a home automation system.",
    "Udit made an AI surveillance camera with YOLOv8.",
    "Udit is building a website for Circuit Forge with Next.js, PostgreSQL and Supabase.",
    "The portfolio website of Udit is written in TypeScript with Next.js.",
    "Udit learned FastAPI, HTTP methods and status codes through backend projects.",
    "Udit uses uv to manage Python projects and environments.",
    "Udit is comfortable with Git, the Linux terminal and VS Code.",
]


def project_questions() -> list[tuple[list[str], str]]:
    """Turn every project into 'what is it' and 'what is it built with' questions."""
    pairs = []
    for name, (what, tools, _) in PROJECTS.items():
        pairs.append(([f"What is {name}?", f"Tell me about {name}.", f"Describe {name}.",
                       f"Can you explain {name}?"], f"{name} is {what}."))
        pairs.append(([f"What is {name} built with?", f"Which tools does {name} use?",
                       f"What is the tech stack of {name}?", f"How was {name} made?"],
                      f"{name} is built with {tools}."))
    return pairs


def main() -> None:
    rng = random.Random(1337)  # fixed seed: the same file every time

    # Paragraphs: each project described in connected sentences.
    blocks = [
        "\n".join([f"{name} is a project by Udit.", f"It is {what}.", f"It uses {tools}.", *facts])
        for name, (what, tools, facts) in PROJECTS.items()
    ]
    blocks.append("\n".join(OTHER_FACTS))
    blocks.append("\n".join(answer for _, answer in PROFILE))

    # Questions: all wordings except the last are always used for training.
    lines, spare = [], []
    for questions, answer in PROFILE + project_questions():
        # Questions about Udit matter most and look alike, so show them more often.
        repeats = PROFILE_REPEATS if (questions, answer) in PROFILE else 1
        lines += [f"{q} {answer}" for q in questions[:-1]] * repeats
        spare.append(f"{questions[-1]} {answer}")
    for name, (_, _, facts) in PROJECTS.items():
        lines += [f"Tell me a fact about {name}. {fact}" for fact in facts]

    # Keep a bit more than 10% of the text for the held-out end of the file.
    rng.shuffle(spare)
    total = sum(len(s) + 1 for s in blocks + lines + spare)
    held_out = []
    while sum(len(s) + 1 for s in held_out) < 0.105 * total:
        held_out.append(spare.pop())

    # Mix questions and paragraphs, so topics are spread through the file.
    lines += spare
    rng.shuffle(lines)
    blocks += ["\n".join(lines[i : i + 8]) for i in range(0, len(lines), 8)]
    rng.shuffle(blocks)

    text = "\n\n".join(blocks) + "\n\n" + "\n".join(held_out) + "\n"
    Path("data.txt").write_text(text, encoding="utf-8")
    print(f"Wrote data.txt: {len(text):,} characters, {text.count(chr(10)):,} lines")


if __name__ == "__main__":
    main()
