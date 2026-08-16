import json

def process_file():
    input_file = "agentic_training_data.jsonl"
    output_file = "agentic_training_data_think.jsonl"
    
    print("Reading and rewriting dataset to include <think> traces...")
    
    with open(input_file, 'r') as f_in, open(output_file, 'w') as f_out:
        for i, line in enumerate(f_in):
            data = json.loads(line)
            
            if "messages" in data:
                # Iterate through messages and wrap the assistant's internal thoughts in <think> tags.
                # If there are no internal thoughts, we synthesize a basic one for training purposes.
                for msg in data["messages"]:
                    if msg["role"] == "assistant":
                        # Simplistic heuristic for this demo:
                        # If it has a thought process or we just want to force one:
                        original_content = msg.get("content", "")
                        
                        # Only modify if it doesn't already have <think>
                        if "<think>" not in original_content:
                            # We'll prepend a generic synthetic think trace if we can't extract one
                            # In a real pipeline, this would use the 2.4T model's distillation traces
                            thought = "I need to analyze the user's request, search the codebase if necessary, and execute the correct tool call or code modification."
                            
                            # Add the tags
                            msg["content"] = f"<think>\n{thought}\n</think>\n\n{original_content}"
                            
            f_out.write(json.dumps(data) + "\n")
            
            if i % 1000 == 0:
                print(f"Processed {i} lines...")
                
    print(f"Successfully rewritten dataset to {output_file}")

if __name__ == "__main__":
    process_file()
