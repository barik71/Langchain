from langchain_core.prompts import PromptTemplate

#template 

template = PromptTemplate(
    template = """Please summarize the research paper titled "{paper_input}" with the following specifications:
    Expalnation style: {style_input}
    Explanation length: {length_input}
    1.Mathematical details:
      -enclude relevant mathematical equatiions if present in the paper
    2. Technical details:
      -include relevant technical details if present in the paper
    if certain details are not present in the paper, do not include them in the summary.Response with : "Insufficient information available " instead of guessing.
    Ensure the summary is concise and focused on the key points of the paper. also clear accurate and relevant to the paper.
    """,
    input_variables=["paper_input", "style_input", "length_input"]
)

template.save("template.json")