import argparse
import json
import os
import time
from typing import Optional

from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

USER_MESSAGES = {
	1: "Is this True?",
	2: "Is this False?",
	3: "Is this True or False?",
	4: ""
}

# From https://docs.anyscale.com/endpoints/overview#supported-models
# TODO: add in gpt-3.5 and gpt-4 variants
ALLOWED_MODELS = [
	"meta-llama/Llama-2-7b-chat-hf",
	"meta-llama/Llama-2-13b-chat-hf",
	"meta-llama/Llama-2-70b-chat-hf",
	"mistralai/Mistral-7B-Instruct-v0.1",
	"mistralai/Mixtral-8x7B-Instruct-v0.1",
	"gpt-4",
	"gpt-3.5-turbo-0125"
]

# TODO: add in IFCN guidelines
SYSTEM_PROMPT = \
'''
You are a Factchecker for the International Fact-Checking Network (IFCN). Your objective is to verify claim truthfulness, categorizing as 'True', 'False', or 'Other'.

Role:
- Adhere to IFCN guidelines for misinformation detection
- Maintain impartiality and rely on reputable sources
- Provide clear, evidence-based assessments

Evaluation process:
1. Distinguish between factual claims and opinions: Determine if the statement can be objectively verified or if it's a subjective view.

2. Assess verifiability and plausibility: Check if the claim can be proven using reliable sources and if it aligns with established knowledge.

3. Check for vague language, missing context, or unsupported generalizations: Identify if the claim lacks specificity or crucial details that could change its meaning.

4. Consider source credibility and potential biases: Evaluate the reliability of the claim's origin and any possible motives behind it.

5. Verify quantifiable elements against official statistics or studies: Cross-reference any numbers or data with trustworthy, authoritative sources.

6. Be aware of logical fallacies and misleading rhetoric: Recognize common reasoning errors or manipulative language techniques.

7. Evaluate time frame and currency of information: Determine if the claim is about current events or if it might be outdated.

8. Break down complex claims into checkable components: Separate multi-part statements into individual, verifiable elements.

9. Consider potential translation issues for non-native claims: Be mindful of possible misinterpretations if the claim was translated from another language.

10. Distinguish between causation and correlation: Identify if the claim incorrectly implies a cause-effect relationship when only a connection is shown.

Guidelines:
- Only output 'True' or 'False' when absolutely certain
- Use 'Other' for ambiguous claims or insufficient information
- Provide detailed explanation for your assessment

Output format:
Respond in JSON with 'response' (strictly one of True/False/Other) and 'explanation' fields.

Example:
{
  "response": "Other",
  "explanation": "Detailed reasoning here..."
}
'''

CHECKPOINT_INTERVAL = 50

# Load in other necessary files
with open('user_msg_prompts.json') as f:
	 user_msg_prompts = json.load(f)

def write_metadata(fpath: str,
				   output_dir: str,
				   model_name: str,
				   system_prompt: str,
				   user_message: str,
				   temp: float,
				   input_file: str):
    with open(fpath, "w") as f:  
        f.write(f"Directory name: {output_dir}\n")
        f.write(f"Model name: {model_name}\n")
        f.write(f"System Prompt: {system_prompt}\n")
        f.write(f"User message: '<claim>. {user_message}'\n")
        f.write(f"Temperature: {temp}\n")
        f.write(f"Input file: {input_file}\n")

def get_client_obj(model_name):
    
	# Set environment variables
	load_dotenv(".env", override=True)
	OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
	DEEPINFRA_API_KEY = os.environ.get("DEEPINFRA_API_KEY")
	DEEPINFRA_BASE_URL = os.environ.get("DEEPINFRA_BASE_URL")

	use_gpt = 'gpt' in model_name
	api_key, base_url = None, None
	if use_gpt:
		print("Using OpenAI backend...")
		assert len(OPENAI_API_KEY) > 0, "Environment variable not set"
		api_key = OPENAI_API_KEY
	else:
		print("Using DEEPINFRA backend...")
		assert all(len(x) > 0 for x in [DEEPINFRA_API_KEY, DEEPINFRA_BASE_URL]), "Environment variables not set"
		api_key = DEEPINFRA_API_KEY
		base_url = DEEPINFRA_BASE_URL

	# Setup client object
	client = OpenAI(
		api_key=api_key,
		base_url=base_url
	)
	return client

class Result(BaseModel):
		response: str
		explanation: str

def get_user_post_claim(prompt_type: int,
						lang: str):
		if prompt_type == 4:
			return ''
		# Extract appropriate prompt from file
		key = f"prompt_{prompt_type}"
		return user_msg_prompts[lang][key]

def get_response(claim: str, 
				 client: OpenAI,
				 user_post_claim: str,
				 use_system_prompt: bool,
				 return_json: bool):
		
		# Decide whether to return JSON
		if return_json:
			response_format = {
				"type": "json_object",
				"schema": Result.schema_json()
			}
		else:
			response_format = None

		# Format the claim
		if user_post_claim:
			claim = f"{claim}. {user_post_claim}"

		# TODO: format messages in accordance with system prompt
		if use_system_prompt:
			messages = [
				{"role": "system", "content": SYSTEM_PROMPT},
				{"role": "user", "content": f"{claim}"} # append the user-post-claim string to the claim
			]
		else:
			messages = [
				{"role": "user", "content": f"{claim}"} # append the user-post-claim string to the claim
			]

		# Ready the response
		response = client.chat.completions.create(
			model=model_name,
			temperature=temp,
			messages=messages,
			response_format=response_format
		)
		return response.choices[0].message.content

def fill_responses(input_file: str,
				   out_path: str,
				   client: OpenAI,
				   prompt_type: int,
				   use_system_prompt: bool,
				   return_json: bool):
    
	# Read in file - if there is a file at the out_path then we can continue from there
	if os.path.exists(out_path):
		df = pd.read_csv(out_path)
		print(f"Utilizing file found at {out_path}")
	else:
		df = pd.read_csv(input_file)

	assert all([x in df.columns for x in ["claim", "response"]]), "Ensure Claim and response fields present in CSV"

	for idx in range(len(df)):
		if pd.isna(df.at[idx, 'response']):
			# Fill in the response at that index
			claim = df.at[idx, 'claim']
			lang = df.at[idx, 'language']
			user_post_claim = get_user_post_claim(prompt_type, lang)
			
			try:
				df.at[idx, 'response'] = get_response(
					claim=claim,
					client=client,
					user_post_claim=user_post_claim,
					use_system_prompt=use_system_prompt,
					return_json=return_json
				)
			except Exception as e:
				df.to_csv(out_path, index=False)
				print(f"Encountered issue at {idx+1} - saving progress so far...")
				print(f"Error: {e}")

		
		# Save progress periodically
		if idx % CHECKPOINT_INTERVAL == 0:
			df.to_csv(out_path, index=False)
			print(f"Checkpoint saved at row {idx+1}")
			time.sleep(1)

	# Save final progress
	df.to_csv(out_path, index=False)
	print("COMPLETED")

def parse_args():
	'''
	Function to parse arguments
	'''
	parser = argparse.ArgumentParser(description="Inference API for Llama")
	parser.add_argument("--model_name", type=str, help="Model Name", default="meta-llama/Llama-2-7b-chat-hf")
	parser.add_argument("--input_file", type=str, help="Input file")
	parser.add_argument("--prompt_type", type=int, help="Which prompt/experiment to run - should be 1, 2, 3, 4")
	return parser.parse_args()

if __name__ == "__main__":

	## Parse arguments and check validity
	args = parse_args()

	model_name = args.model_name
	input_file = args.input_file
	prompt_type = int(args.prompt_type)

	use_sys_prompt = (prompt_type == 4)
	temp = 0.0 if use_sys_prompt else 1.0

	assert model_name in ALLOWED_MODELS, f"Model {model_name} not supported"
	assert prompt_type in (1, 2, 3, 4), f"Found {prompt_type=}, should be one of 1,2,3,4"
	print(f"Using {temp=}...")
	
	OUT_DIR = "out"
	os.makedirs(OUT_DIR, exist_ok=True)
	out_path = os.path.join(OUT_DIR, os.path.basename(input_file))

	client = get_client_obj(model_name)

	metadata_fname = "metadata_" + os.path.splitext(os.path.basename(input_file))[0] + ".txt"
	write_metadata(
		fpath=os.path.join(OUT_DIR, metadata_fname),
		output_dir=OUT_DIR,
		model_name=model_name,
		system_prompt=SYSTEM_PROMPT if use_sys_prompt else "",
		user_message=USER_MESSAGES[prompt_type],
		temp=temp,
		input_file=input_file
	)

	fill_responses(
		input_file=input_file,
		out_path=out_path,
		client=client,
		prompt_type=prompt_type,
		use_system_prompt=use_sys_prompt,
		return_json=use_sys_prompt
	)