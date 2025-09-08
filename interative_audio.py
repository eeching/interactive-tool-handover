import openai
import json
import sounddevice as sd
import soundfile as sf
import pdb
import os



# -------------------------
# Tool inventory
# -------------------------
tool_names = [
    "big_hammer", "glue_gun", "sanding_block", "electric_screwer",
    "gold_puller", "long_puller", "putty_pot", "spatula", "sponge", "tape"
]

auxiliary_tool_names = {
    "sand_paper": (40, 320, 2000, 5000, 10000),
    "puller_pad": ("long", "short", "small", "medium", "big"),
    "polishing_wheel": ("black", "green", "red", "pink")
}

TOOLS = tool_names + list(auxiliary_tool_names.keys())

WAKE_WORDS = ["hi robi", "hey robi", "robi", "lobi", "roby", "rony", "rovi", "robbi"]
EXIT_WORDS = ["no", "no thanks", "that's all", "nothing", "exit", "quit", "bye"]

openai.api_key = os.getenv("OPENAI_API_KEY")

# -------------------------
# Helper: nice formatting
# -------------------------
def format_tool_name(tool_str: str) -> str:
    """
    Convert internal tool string like "sand_paper:2000"
    into a nice human-friendly phrase.
    """
    if ":" in tool_str:
        family, attr = tool_str.split(":", 1)
        family_print = family.replace("_", " ")

        if family == "sand_paper":
            return f"{attr}-grit {family_print}"
        elif family == "puller_pad":
            return f"{attr} {family_print}"
        elif family == "polishing_wheel":
            return f"{attr} {family_print}"
        else:
            return f"{attr} {family_print}"
    else:
        return tool_str.replace("_", " ")
    

# -------------------------
# Speech I/O helpers 
# -------------------------
# -------------------------
# Audio helpers
# -------------------------
def record_audio(seconds=4, filename="input.wav"):
    """Record audio from the default input device using sounddevice."""
    fs = 16000  # Whisper prefers 16kHz

    try:
        default_input = sd.default.device[0]  # index of default input
        default_info = sd.query_devices(default_input)
        print(f"Using input device: {default_info['name']}")
    except Exception:
        print("Could not detect default input device, using system default.")

    print("Recording...")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()  # wait until recording finished
    sf.write(filename, audio, fs)
    print(f"Done recording. Saved to {filename}")
    return filename

def speech_to_text(audio_path):
    """Transcribe speech and normalize into English if not already."""
    with open(audio_path, "rb") as f:
        transcript = openai.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=f,
            # The "prompt" nudges the model to output English
            prompt="Transcribe the following audio into English text only."
        )
    return transcript.text.lower().strip()

def text_to_speech(text, out_file="output.wav"):
    """Use GPT TTS API to speak text aloud."""
    resp = openai.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice="alloy",
        input=text
    )
    with open(out_file, "wb") as f:
        f.write(resp.read())
    # play audio
    os.system(f"afplay {out_file}")  # macOS; replace with `aplay` on Linux
    return out_file

# -------------------------
# LLM grounding
# -------------------------

def ground_tool_from_instruction(instruction, tools):
    """
    Ask GPT to map the instruction to possible tools from inventory.
    Returns dict {tool: probability} normalized.
    """
    prompt = f"""
        You are an assistant helping to identify which tool a human wants.
        Atomic tools: {tool_names}
        Auxiliary tools with attributes: {auxiliary_tool_names}
        Instruction: "{instruction}"

        Rules:
        - Always respond in JSON only: {{"tool_name": probability, ...}}
        - If the request clearly matches an atomic tool (or its described purpose), assign probability 1.0 to that tool.
        Example: "hammer the nail" → {{"big_hammer": 1.0}}
        - If the request clearly matches an auxiliary tool with an attribute (grit/size/color), return family:attribute with probability 1.0.
        Example: "2000 grit sandpaper" → {{"sand_paper:2000": 1.0}}
                "green wheel" → {{"polishing_wheel:green": 1.0}}
        - If the request matches an auxiliary tool but no attribute is given, return the family name with probability 1.0.
        Example: "sandpaper" → {{"sand_paper": 1.0}}
        - If the request is ambiguous and could map to multiple tools, assign probabilities across the plausible options.
        - Distribute probabilities fairly (avoid extreme 0.9 vs 0.1 unless one is much more likely).
        - Do not assign more than 0.7 to any tool unless the match is exact.
        Example: "something sticky" → {{"glue_gun": 0.5, "tape": 0.5}}
        """
    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": prompt}],
        temperature=0
    )
    try:
        tools_probs = json.loads(response.choices[0].message.content)
    except Exception as e:
        print("Parse error:", e)
        tools_probs = {}

    return tools_probs

def ground_tool_from_candidates(instruction, candidates, mode="tools", family=None):
    """
    Clarify user intent from restricted options.

    Args:
        instruction (str): what the human said
        candidates (list[str]): valid options (tool names or attributes)
        mode (str): "tools" or "attributes"
        family (str): required if mode="attributes", e.g. "sand_paper"

    Returns:
        dict: {resolved_string: 1.0}
              e.g. {"glue_gun": 1.0}  (tools mode)
                   {"sand_paper:2000": 1.0} (attributes mode)
    """

    if mode == "tools":
        prompt = f"""
        You are resolving ambiguity between tool types.
        The available tool options are: {candidates}
        The human answered: "{instruction}"

        Rules:
        - Pick the single best match from the options list.
        - Respond ONLY in JSON: {{"<chosen_tool>": 1.0}}
        """

    elif mode == "attributes":
        prompt = f"""
        You are resolving ambiguity for attributes of a tool family.
        The tool family is: {family}
        The available attribute options are: {candidates}
        The human answered: "{instruction}"

        Rules:
        - Pick the single best attribute from the options list.
        - Respond ONLY in JSON: {{"{family}:<chosen_attribute>": 1.0}}
        """

    else:
        raise ValueError("mode must be 'tools' or 'attributes'")

    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": prompt}],
        temperature=0
    )

    try:
        return json.loads(response.choices[0].message.content)
    except Exception:
        print("Parse error, raw:", response.choices[0].message.content)
        return {}


# -------------------------
# Decision logic
# -------------------------
def choose_tool(tools_probs, threshold=0.7):
    """
    Decide if a tool is confident enough.
    Accepts auxiliary tools with attributes like "sand_paper:2000".
    If only family name is returned (no attribute), force clarification.
    """
    if not tools_probs:
        return None

    sorted_tools = sorted(tools_probs.items(), key=lambda x: -x[1])
    best_tool, best_prob = sorted_tools[0]

    # Case: auxiliary family without attribute -> not resolved
    if best_tool in auxiliary_tool_names:
        return None

    # Case: auxiliary tool with attribute (e.g. sand_paper:2000)
    if ":" in best_tool:
        family, attr = best_tool.split(":", 1)
        if family in auxiliary_tool_names and attr in map(str, auxiliary_tool_names[family]):
            return best_tool  # fully resolved auxiliary tool

    # Case: atomic tool with strong confidence
    if best_prob >= threshold and (len(sorted_tools) == 1 or best_prob > sorted_tools[1][1]):
        return best_tool

    return None
    
# -------------------------
# Clarification logic
# -------------------------
def clarify(tools_probs):
    """
    Generate a clarifying question if grounding is ambiguous
    or auxiliary attribute is missing.
    Returns (question, pending_family)
    """
    sorted_tools = sorted(tools_probs.items(), key=lambda x: -x[1])
    top_tool = sorted_tools[0][0] if sorted_tools else None

    # Case 1: auxiliary family but missing attribute
    if top_tool in auxiliary_tool_names:
        options = ", ".join(map(str, auxiliary_tool_names[top_tool]))
        q = f"Which {top_tool.replace('_', ' ')} do you need? Options: {options}."
        return q, top_tool

    # Case 2: ambiguous among top 2 tools
    candidates = [t for t, _ in sorted_tools[:2]]
    if len(candidates) == 2:
        q = f"Did you mean {candidates[0]} or {candidates[1]}?"
        return q, None

    return "Sorry, I didn’t catch that. Could you rephrase?", None


# -------------------------
# Interactive loop
# -------------------------
def interactive_tool_handover():
    text_to_speech("Say Hi Robi to wake me up.")
    while True:
        audio = record_audio()
        user_text = speech_to_text(audio)
        print("Heard:", user_text)
        if any(w in user_text for w in WAKE_WORDS):
            text_to_speech("Yes? Which tool do you need?")
            break

    pending_family = None
    pending_candidates = None
    mode = None

    while True:
        audio = record_audio()
        instruction = speech_to_text(audio)
        print("Instruction:", instruction)

        # 🔚 graceful exit
        if any(phrase in instruction for phrase in EXIT_WORDS):
            text_to_speech("Alright, happy to help. Goodbye!")
            break

        # If we are resolving a clarification
        if pending_candidates:
            result = ground_tool_from_candidates(
                instruction,
                pending_candidates,
                mode=mode,
                family=pending_family
            )
            print("Clarification grounding:", result)

            if result:
                chosen = list(result.keys())[0]
                nice = format_tool_name(chosen)
                text_to_speech(f"Got it. Handing you the {nice}.")
                # reset state so we can keep listening
                pending_family = None
                pending_candidates = None
                mode = None
                text_to_speech("Anything else?")
                continue
            else:
                text_to_speech("Sorry, I didn’t understand. Could you repeat?")
                continue

        # Normal grounding
        tools_probs = ground_tool_from_instruction(instruction, TOOLS)
        print("LLM grounding:", tools_probs)

        chosen = choose_tool(tools_probs)
        if chosen:
            nice = format_tool_name(chosen)
            text_to_speech(f"Got it. Handing you the {nice}.")
            # 🔄 reset state and keep conversation alive
            pending_family = None
            pending_candidates = None
            mode = None
            text_to_speech("Anything else?")
        else:
            # Generate clarification question
            sorted_tools = sorted(tools_probs.items(), key=lambda x: -x[1])
            top_tool = sorted_tools[0][0] if sorted_tools else None

            if top_tool in auxiliary_tool_names:
                # Attribute clarification
                pending_family = top_tool
                pending_candidates = [str(x) for x in auxiliary_tool_names[top_tool]]
                mode = "attributes"
                options = ", ".join(pending_candidates)
                text_to_speech(f"Which {top_tool.replace('_', ' ')} do you need? Options: {options}.")
            else:
                # Ambiguous tools
                candidates = [t for t, _ in sorted_tools[:2]]
                if len(candidates) == 2:
                    pending_candidates = candidates
                    mode = "tools"
                    text_to_speech(f"Did you mean {candidates[0]} or {candidates[1]}?")
                else:
                    text_to_speech("Sorry, I didn’t catch that. Could you rephrase?")


def test_recording():
    file = record_audio(3, "test.wav")
    print("Saved test.wav, try playing it with:")
    print("afplay test.wav")  # macOS

def test_transcription():
    file = record_audio(3, "test.wav")
    text = speech_to_text(file)
    print("Transcribed:", text)

def test_wake_word():
    text_to_speech("Say Hi Robi to wake me up.")
    while True:
        audio = record_audio(3)  # 3s recording
        user_text = speech_to_text(audio)
        print("Heard:", user_text)
        if any(w in user_text for w in WAKE_WORDS):
            text_to_speech("Yes? Which tool do you need?")
            break

def test_grounding_loop():

    pending_family = None
    pending_candidates = None
    mode = None

    while True:
        instruction = input("Response: ")

        # If we are resolving a clarification
        if pending_candidates:
            result = ground_tool_from_candidates(
                instruction,
                pending_candidates,
                mode=mode,
                family=pending_family
            )
            print("Clarification grounding:", result)

            if result:
                chosen = list(result.keys())[0]
                nice = format_tool_name(chosen)
                text_to_speech(f"Got it. Handing you the {nice}.")
                break
            else:
                text_to_speech("Sorry, I didn’t understand. Could you repeat?")
                continue

        # Normal grounding
        tools_probs = ground_tool_from_instruction(instruction, TOOLS)
        print("LLM grounding:", tools_probs)

        chosen = choose_tool(tools_probs)
        if chosen:
            nice = format_tool_name(chosen)
            text_to_speech(f"Got it. Handing you the {nice}.")
            break
        else:
            # Clarification step
            sorted_tools = sorted(tools_probs.items(), key=lambda x: -x[1])
            top_tool = sorted_tools[0][0] if sorted_tools else None

            if top_tool in auxiliary_tool_names:
                # Attribute clarification
                pending_family = top_tool
                pending_candidates = [str(x) for x in auxiliary_tool_names[top_tool]]
                mode = "attributes"
                options = ", ".join(pending_candidates)
                text_to_speech(f"Which {top_tool.replace('_', ' ')} do you need? Options: {options}.")
            else:
                # Ambiguous tools
                candidates = [t for t, _ in sorted_tools[:2]]
                if len(candidates) == 2:
                    pending_candidates = candidates
                    mode = "tools"
                    text_to_speech(f"Did you mean {candidates[0]} or {candidates[1]}?")
                else:
                    text_to_speech("Sorry, I didn’t catch that. Could you rephrase?")

if __name__ == "__main__":

    # step 0: For testing recording
    # test_recording()

    # step 1: Test transcription
    # test_transcription()

    # step 2: test wake word detection
    # test_wake_word()

    # step 3: Test grounding logic with text input
    # "I need to hammer this nail" # should ground to big_hammer
    # "give me sandpaper" # should ask which grit.
    # "something sticky" # should clarify glue_gun vs tape.
    test_grounding_loop()

    # interactive_tool_handover()