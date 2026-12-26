
# Build faiss customized library
cd faiss
sh build_from_source.sh
sh install.sh

# IMPORTANT: Reinstall faiss to fix PEP 660 editable install issue
# The modern editable install doesn't execute __init__.py properly
cd build/faiss/python
python setup.py develop
cd ../../..

# Build HedraRAG
cd ../HedraRAG
pip install -e .

# Build Langchain (Optional)
# cd ../LangChain
# pip install -r requirements.txt
