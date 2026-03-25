import os
import json
from langchain_openai import ChatOpenAI 
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

def evaluate_trajectory(final_state : dict) -> dict:
    """
    Check if the agent followed the corrct steps.

    Expected trajectory for CineAgent:
    1. Search Web was called
    2. format script was called
    3. creative notes exists
    4. titles exists
    5. final_script exists
    """

    messages = final_state.get('messages',[])

    tools_called = []
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                tools_called.append(tool_call['name'])

    print(f"Tools Called: {tools_called}")

    #Run each check
    checks = {
        'search_web_called' : "search_web" in tools_called,
        'format_script_called': "format_script" in tools_called,
        'search_before_format' : (
            tools_called.index("search_web") < tools_called.index("format_script")
            if "search_web" in tools_called and "format_script" in tools_called
            else False
        ),
        'creative_notes_exists' : bool(final_state.get("creative_notes","")),
        'titles_exist' : bool(final_state.get("titles","")),
        'final_script_exists' : bool(final_state.get("final_script","")),
    }

    #Calculate score
    passed = sum(checks.values())
    total = len(checks)
    score = round(passed/ total, 2)

    return {
        'type' : "trajectory",
        "checks" : checks,
        "passed": passed,
        "total" : total,
        "score" : score,
        "tools_called" : tools_called
    }


def evaluate_tool_accuracy(final_state : dict) -> dict:
    """
    Checks if tools were called with valid arguments.
    
    Rules:
      search_web   → query must be 3-20 words, not empty
      format_script → raw_script must exist, platform must exist
    """
    messages = final_state.get("messages", [])
    
    tool_results = [] 

    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                if tool_name == "search_web":
                    query = tool_args.get("query", "")

                    word_count = len(query.strip().split())

                    is_valid = (
                        query.strip() != "" and
                        word_count >= 3 and
                        word_count <= 20
                    )

                    tool_results.append(
                        {
                            "tool" : tool_name,
                            "args" : tool_args,
                            "valid" : is_valid,
                            "reason" : (
                                "valid query" if is_valid
                                else f"invalid query: '{query}' ({word_count}) words"
                            )
                        }
                    )
                elif tool_name == "format_script":
                    raw_script = tool_args.get("raw_script", "")
                    platform = tool_args.get("platform", "")
                    
                    is_valid = (
                        bool(raw_script.strip()) and  # script not empty
                        bool(platform.strip())         # platform not empty
                    )
                    
                    tool_results.append({
                        "tool": tool_name,
                        "args": {
                            "platform": platform,
                            "raw_script_length": len(raw_script),
                        },
                        "valid": is_valid,
                        "reason": (
                            "valid args" if is_valid
                            else "missing raw_script or platform"
                        )
                    })

    # Calculate accuracy
    total = len(tool_results)
    valid = sum(1 for r in tool_results if r["valid"])
    accuracy = round(valid / total, 2) if total > 0 else 0.0

    return {
        "type": "tool_accuracy",
        "tool_results": tool_results,
        "valid_calls": valid,
        "total_calls": total,
        "accuracy": accuracy,
    }


def evaluate_output_quality(final_state : dict) -> dict:
    final_script = final_state.get("final_script", "")

    if not final_script:
        return {
            "type" : "output_quality",
            "error" : "No final script found",
            "score" : 0.0,
            "passed" : False
        }
    

    prompt = f"""
        You are an expert video script evaluator.
        Score this script on each dimension from 0-10.
        Be precise — use the full range, not just 7-8 every time.

        SCRIPT TO EVALUATE:
        {final_script[:2000]}

        Score each dimension:
        CLARITY (0-10): Is the message easy to understand?
        ENGAGEMENT (0-10): Would viewers keep watching?
        STRUCTURE (0-10): Good beginning, middle, end?
        HOOK (0-10): Does it grab attention in first 3 seconds?

        Respond ONLY in this JSON format, no extra text:
        {{
        "clarity": <score>,
        "engagement": <score>,
        "structure": <score>,
        "hook": <score>,
        "feedback": "<one sentence explanation>"
        }}
    """

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),
        temperature=0
    )

    response = llm.invoke([
        SystemMessage(content="You are a precise script evaluator. Return only valid JSON format"),
        HumanMessage(content=prompt)
    ])

    raw = response.content.strip()
    raw = raw.replace("```json","").replace("```","").strip()

    scores = json.loads(raw)

    clarity    = float(scores.get("clarity", 5))
    engagement = float(scores.get("engagement", 5))
    structure  = float(scores.get("structure", 5))
    hook       = float(scores.get("hook", 5))
    overall    = round((clarity + engagement + structure + hook) / 4, 2)
    passed     = overall >= 6.0

    return {
        "type": "output_quality",
        "scores": {
            "clarity": clarity,
            "engagement": engagement,
            "structure": structure,
            "hook": hook,
            "overall": overall,
        },
        "feedback": scores.get("feedback", ""),
        "passed": passed,
    }