# Interactive Tool Handover Agent

This is a voice-based agent that listens to human instructions, grounds them to a known set of tools (atomic and auxiliary with attributes), and hands over the correct tool.  
If the request is **ambiguous**, Robi asks clarifying questions until the request is resolved.  

---

## Features
- **Wake word activation** (“Hi Robi”).  
- **Speech-to-text** using OpenAI Whisper (`gpt-4o-mini-transcribe`).  
- **LLM-based tool grounding** (maps user intent to known tools).  
- **Clarification loop** for ambiguity (e.g. `"something sticky"` → glue gun or tape).  
- **Auxiliary tools with attributes** (e.g. `"sand_paper:2000"`, `"polishing_wheel:green"`).  
- **Text-to-speech** responses using OpenAI TTS.  
- **Continuous loop** — after each handover, Robi asks *“Anything else?”*  
- **Graceful exit** — if you say *“no thanks”*, *“exit”*, or *“bye”*, Robi stops.  

---

## Requirements

Install with:

```
pip install -r requirements.txt
```

## Setup

### 1. Clone repository
```
git clone https://github.com/eeching/interactive-tool-handover.git
cd interactive-tool-handover
```

### 2. Install dependencies
bash
Copy code
pip install -r requirements.txt

### 3. Set OpenAI API Key
On macOS/Linux:

```
export OPENAI_API_KEY="sk-your_api_key_here"
```

On Windows PowerShell:

```
setx OPENAI_API_KEY "sk-your_api_key_here"
```

Verify it is set:

```
echo $OPENAI_API_KEY       # macOS/Linux
echo $env:OPENAI_API_KEY   # Windows
```

## Run Interative Audio 

```
python interactive_audio.py
```

Robi will say:

```
Say Hi Robi to wake me up.
```
### Test Cases & Expected Behavior

#### 1. Wake word
- **You:** `robi`  
- **Robi:** *“Yes? Which tool do you need?”*

---

#### 2. Atomic tool
- **You:** `I need to hammer this nail`  
- **Robi:** *“Got it. Handing you the big hammer. Anything else?”*

---

#### 3. Auxiliary tool with attribute
- **You:** `2000 grit sandpaper`  
- **Robi:** *“Got it. Handing you the 2000-grit sand paper. Anything else?”*

---

#### 4. Auxiliary tool without attribute
- **You:** `give me sandpaper`  
- **Robi:** *“Which sand paper do you need? Options: 40, 320, 2000, 5000, 10000.”*  
- **You:** `2000`  
- **Robi:** *“Got it. Handing you the 2000-grit sand paper. Anything else?”*

---

#### 5. Ambiguous request
- **You:** `something sticky`  
- **Robi:** *“Did you mean glue_gun or tape?”*  
- **You:** `tape`  
- **Robi:** *“Got it. Handing you the tape. Anything else?”*

---

#### 6. Exit gracefully
- **You:** `no thanks`  
- **Robi:** *“Alright, happy to help. Goodbye!”*  
*(Program exits)*

---

### Summary of Expected Behavior
- Robi **never terminates** after a single tool — it loops until you say exit words.  
- Robi **clarifies** when ambiguous (either between tools or missing attributes).  
- Robi **speaks out tool names naturally** (e.g. *“2000-grit sand paper”* not `sand_paper:2000`).  
- Robi exits politely when asked.  
