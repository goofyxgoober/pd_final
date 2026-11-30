FROM public.ecr.aws/lambda/python:3.12

ENV EMBED_CACHE_DIR=/opt/embed_cache
ENV PYTHONUNBUFFERED=1

WORKDIR ${LAMBDA_TASK_ROOT}

# Install search-specific dependencies
COPY lambda_search/requirements-search.txt ./requirements-search.txt
RUN pip install --no-cache-dir -r requirements-search.txt

# Copy only search-related modules
COPY patchdiff/__init__.py ./patchdiff/__init__.py
COPY patchdiff/config.py ./patchdiff/config.py
COPY patchdiff/db.py ./patchdiff/db.py
COPY patchdiff/bm25.py ./patchdiff/bm25.py
COPY patchdiff/preprocess.py ./patchdiff/preprocess.py
COPY patchdiff/embeddings/ ./patchdiff/embeddings/
COPY patchdiff/search/ ./patchdiff/search/

# Copy handler
COPY lambda_search/handler.py ./handler.py

# Pre-download ONNX embedding model weights into the image
RUN python -c "from patchdiff.embeddings.embedder import Embedder; Embedder()._load()"

# Confirm no import pulls in openai or Flask
RUN python -c "import sys, handler; assert 'openai' not in sys.modules, 'openai was imported'; assert 'flask' not in sys.modules, 'flask was imported'"

CMD ["handler.handler"]
