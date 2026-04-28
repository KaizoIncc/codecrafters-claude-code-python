import argparse
import os
import sys
import json

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", "--prompt", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # Initialize conversation history
    messages = [{"role": "user", "content": args.prompt}]

    # Agent loop
    while True:
        # Send request to API with current messages
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "description": "Read and return the contents of a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path to the file to read"
                                }
                            },
                            "required": ["file_path"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Write",
                        "description": "Write content to a file",
                        "parameters": {
                            "type": "object",
                            "required": ["file_path", "content"],
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path of the file to write to"
                                },
                                "content": {
                                    "type": "string",
                                    "description": "The content to write to the file"
                                }
                            }
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "description": "Execute a shell command",
                        "parameters": {
                            "type": "object",
                            "required": ["command"],
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "The command to execute"
                                }
                            }
                        }
                    }
                }
            ]
        )
        
        # Extract the assistant's message
        assistant_message = chat.choices[0].message
        
        # Append assistant message to conversation history
        messages.append({
            "role": "assistant",
            "content": assistant_message.content,
            "tool_calls": assistant_message.tool_calls
        })
        
        # Check if there are tool calls
        if assistant_message.tool_calls:
            # Execute each tool call
            for tool_call in assistant_message.tool_calls:
                if tool_call.type == "function":
                    function_name = tool_call.function.name
                    if function_name == "Read":
                        if tool_call.function.arguments:
                            arguments = json.loads(tool_call.function.arguments)
                            file_path = arguments.get("file_path")
                            if file_path:
                                try:
                                    # Read the file
                                    with open(file_path, "r") as f:
                                        file_content = f.read()
                                    
                                    # Append tool result to messages
                                    messages.append({
                                        "role": "tool",
                                        "tool_call_id": tool_call.id,
                                        "content": file_content
                                    })
                                except Exception as e:
                                    # If there's an error, return it as content
                                    messages.append({
                                        "role": "tool",
                                        "tool_call_id": tool_call.id,
                                        "content": f"Error reading file: {e}"
                                    })
                    elif function_name == "Write":
                        if tool_call.function.arguments:
                            arguments = json.loads(tool_call.function.arguments)
                            file_path = arguments.get("file_path")
                            content = arguments.get("content")
                            if file_path and content is not None:
                                try:
                                    # Write to the file
                                    with open(file_path, "w") as f:
                                        f.write(content)
                                    
                                    # Append success message to messages
                                    messages.append({
                                        "role": "tool",
                                        "tool_call_id": tool_call.id,
                                        "content": f"Successfully wrote to {file_path}"
                                    })
                                except Exception as e:
                                    # If there's an error, return it as content
                                    messages.append({
                                        "role": "tool",
                                        "tool_call_id": tool_call.id,
                                        "content": f"Error writing to file: {e}"
                                    })
                    elif function_name == "Bash":
                        if tool_call.function.arguments:
                            arguments = json.loads(tool_call.function.arguments)
                            command = arguments.get("command")
                            if command:
                                try:
                                    # Execute the bash command
                                    result = os.popen(command).read()
                                    
                                    # Append command output to messages
                                    messages.append({
                                        "role": "tool",
                                        "tool_call_id": tool_call.id,
                                        "content": result
                                    })
                                except Exception as e:
                                    # If there's an error, return it as content
                                    messages.append({
                                        "role": "tool",
                                        "tool_call_id": tool_call.id,
                                        "content": f"Error executing command: {e}"
                                    })
            # Continue the loop to let the model process the tool results
            continue
        else:
            # No tool calls - print the final response and exit
            if assistant_message.content:
                print(assistant_message.content)
            break


if __name__ == "__main__":
    main()