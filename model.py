"""
Tiny GPT From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_vocab
def build_vocab(text):
    """Return a sorted list of unique characters in text."""
    # Trả về các kí tự duy nhất và đã sắp xếp
    char = sorted(list(set(''.join(text))))
    return char

# Step 2 - build_stoi
def build_stoi(vocab):
    """Return a dict mapping each character in vocab to its index."""
    # Gắn các kí tự trong vocab với các chỉ mục của chính nó
    stoi = {}
    for i, ch in enumerate(vocab):
        stoi[ch] = i 
    return stoi

# Step 3 - build_itos
def build_itos(vocab):
    """Return a dict mapping each index 0..len(vocab)-1 to its character."""
    # Đảo ngược lại thứ tự gán kí tự với chỉ mục
    itos = {}
    for i, ch in enumerate(vocab):
        itos[i] = ch 
    return itos

# Step 4 - encode_char
def encode_char(ch, stoi):
    """Return the integer token id for a single character ch using stoi."""
    # Trả về chỉ mục của ch trong từ điển stoi
    return stoi[ch]

# Step 5 - encode_string
def encode_string(text, stoi):
    """Encode a full string into a list of token ids using stoi."""
    # Trả về một mảng chỉ mục các kí tự trong text ứng với danh sách stoi
    idx = []
    for i in text:
        idx.append(stoi[i])
    return idx

# Step 6 - decode_int
def decode_int(token_id, itos):
    """Return the single character mapped to token_id by itos."""
    # Trả về giá trị tại chỉ mục token_id
    return itos[token_id]

# Step 7 - decode_ids
def decode_ids(ids, itos):
    """Decode a list of token ids into a string using itos."""
    # Trả về text thuộc các chỉ mục ids
    text = []
    for i in ids:
        text.append(itos[i])
    res = ''.join(text)
    return res

# Step 8 - make_1d_array
import numpy as np

def make_1d_array(values):
    """Create a 1D NumPy array from a Python list of numbers."""
    # Chuyển đầu vào từ list thành một mảng array
    return np.asarray(values)

# Step 9 - get_array_shape
import numpy as np

def get_array_shape(arr):
    """Return the shape tuple of a NumPy array."""
    # TODO: return the shape of arr
    arr = np.asarray(arr)
    return arr.shape

# Step 10 - get_array_dtype
import numpy as np

def get_array_dtype(arr):
    """Return the dtype of a NumPy array."""
    # TODO: return the dtype attribute of arr
    arr = np.asarray(arr)
    return arr.dtype

# Step 11 - make_2d_zeros
import numpy as np

def make_2d_zeros(rows, cols):
    """Return a 2D NumPy array of zeros with shape (rows, cols)."""
    # TODO: allocate a (rows, cols) array of zeros and return it
    arr = np.zeros((rows, cols))
    return arr

# Step 12 - make_2d_random
import numpy as np

def make_2d_random(rows, cols, seed):
    """Return a (rows, cols) array of uniform floats in [0, 1) seeded by `seed`."""
    # TODO: build a seeded RNG and draw a (rows, cols) uniform sample in [0, 1).
    rng = np.random.default_rng(seed)
    arr = rng.uniform(low = 0, high = 1, size = (rows, cols))
    return arr

# Step 13 - index_element
def index_element(arr, i, j):
    """Return the scalar element at position (i, j) of a 2D array."""
    # TODO: return the value at row i, column j of arr
    return arr[i][j]

# Step 14 - slice_row
import numpy as np

def slice_row(arr, i):
    """Return row i of a 2D array as a 1D view."""
    # TODO: return the i-th row of arr as a 1D array of shape (C,)
    arr = np.asarray(arr)
    return arr[i, :]

# Step 15 - slice_column
import numpy as np

def slice_column(arr, j):
    """Return column j of a 2D array as a 1D array of length R."""
    # TODO: index into arr to extract the j-th column as a 1D array.
    arr = np.asarray(arr)
    return arr[:, j]

# Step 16 - slice_subblock
import numpy as np

def slice_subblock(arr, r0, r1, c0, c1):
    """Return the sub-block arr[r0:r1, c0:c1] of a 2D array."""
    # TODO: return the rectangular sub-block of arr bounded by rows [r0,r1) and cols [c0,c1).
    arr = np.asarray(arr)
    return arr[r0:r1, c0:c1]

# Step 17 - elementwise_add
import numpy as np

def elementwise_add(a, b):
    """Return the elementwise sum of two same-shape arrays."""
    # TODO: return a new array whose entries are the pairwise sums of a and b
    a = np.asarray(a)
    b = np.asarray(b)
    sum = np.add(a, b)
    return sum

# Step 18 - elementwise_multiply
import numpy as np

def elementwise_multiply(a, b):
    """Return the elementwise product of two same-shape arrays."""
    # TODO: compute the elementwise (Hadamard) product of a and b
    return a * b

# Step 19 - scalar_broadcast_add
import numpy as np

def scalar_broadcast_add(arr, scalar):
    """Return a new array equal to arr with scalar added to every element."""
    # TODO: add a Python scalar to every element of an array via broadcasting
    return arr + scalar

# Step 20 - vector_matrix_broadcast_add
import numpy as np

def vector_matrix_broadcast_add(matrix, vector):
    """Add a 1D vector to each row of a 2D matrix via broadcasting."""
    # TODO: return matrix + vector broadcast across rows
    return np.add(matrix, vector)

# Step 21 - array_exp
import numpy as np

def array_exp(arr):
    """Return the elementwise exponential of arr."""
    # TODO: apply elementwise exponential to arr and return the result
    return np.exp(arr)

# Step 22 - array_log
import numpy as np

def array_log(arr):
    """Return the elementwise natural log of arr (assumes arr > 0)."""
    # TODO: apply elementwise natural log to arr and return the result
    return np.log(arr)

# Step 23 - sum_all
import numpy as np

def sum_all(arr):
    """Return the sum of every element of arr as a scalar."""
    # TODO: collapse every element of arr into a single scalar total
    return np.sum(arr)

# Step 24 - sum_axis0
import numpy as np

def sum_axis0(arr):
    """Sum a 2D array along axis 0, collapsing rows into a 1D vector of column sums."""
    # TODO: reduce the row dimension of arr so the result has shape (C,).
    return np.sum(arr, axis=0)

# Step 25 - sum_axis1
import numpy as np

def sum_axis1(arr):
    """Sum a 2D array along axis 1, returning a 1D array of row sums."""
    # TODO: collapse the column dimension by summing each row
    return np.sum(arr, axis=1)

# Step 26 - max_along_axis
import numpy as np

def max_along_axis(arr, axis):
    """Return the maximum of arr along the given axis, with that axis removed."""
    # TODO: compute the maximum value of arr along the given axis
    return np.max(arr, axis=axis)

# Step 27 - matmul
import numpy as np

def matmul(a, b):
    """Return the matrix product a @ b for 2D arrays a (M,K) and b (K,N)."""
    # TODO: compute the matrix product of a and b
    return np.matmul(a, b)

# Step 28 - transpose_matrix
def transpose_matrix(arr):
    """Return the transpose of a 2D array."""
    # TODO: return the transpose of arr using the .T attribute
    return arr.T

# Step 29 - sum_keepdims
import numpy as np

def sum_keepdims(arr, axis):
    """Sum along `axis` while keeping that dimension as size 1."""
    # TODO: sum along the given axis preserving the reduced dim as size 1
    return np.sum(arr, axis=axis, keepdims=True)

# Step 30 - naive_softmax_1d
import numpy as np

def naive_softmax_1d(logits):
    """Compute softmax of a 1D logits vector via the direct exp/sum formula."""
    # TODO: exponentiate the logits, then divide by their total sum
    return array_exp(logits) / sum_all(array_exp(logits))

# Step 31 - softmax_overflow_demo
def softmax_overflow_demo(large_value):
    """Show that naive exp overflows on a large logit.

    Return {'naive_exp': float, 'overflowed': bool}.
    """
    # TODO: exponentiate large_value via array_exp and report whether it is inf.
    naive_exp = array_exp(large_value)
    overflowed = naive_exp == float('inf')
    return {
        "naive_exp": naive_exp,
        "overflowed": overflowed
    }

# Step 32 - stable_softmax_1d
import numpy as np

def stable_softmax_1d(logits):
    """Numerically stable softmax over a 1D logits vector."""
    # TODO: subtract the max before exponentiating, then normalize.
    logits = logits - np.max(logits)
    return naive_softmax_1d(logits)

# Step 33 - stable_softmax_2d_rowwise
import numpy as np

def stable_softmax_2d_rowwise(logits):
    """Row-wise numerically stable softmax of a 2D logits array."""
    # TODO: turn each row of logits into a probability distribution without overflowing
    logits = logits - np.max(logits, axis=1, keepdims=True)
    arr_exp = array_exp(logits)
    return arr_exp / sum_keepdims(arr_exp, axis=1)

# Step 34 - read_text_file
def read_text_file(text_blob):
    """Return text_blob unchanged after validating it is a non-empty string."""
    # TODO: validate that text_blob is a non-empty str and return it as the corpus string
    if not isinstance(text_blob, str):
        raise TypeError("text_blob must be a string")
    if not text_blob.strip():
        raise ValueError("text_blob must be a non-empty string")
    return text_blob

# Step 35 - encode_corpus_to_int_array
def encode_corpus_to_int_array(text, stoi):
    """Convert the corpus string into a 1D NumPy int64 array of token ids."""
    # TODO: map every character in text through stoi and return as a 1D int64 array
    arr = []
    for ch in text:
        arr.append(stoi[ch])
    return np.asarray(arr)

# Step 36 - pick_split_point
def pick_split_point(n, train_frac):
    """Return integer split index so data[:idx] is train and data[idx:] is val."""
    # TODO: compute the integer split index from n and train_frac
    return int(n * train_frac)

# Step 37 - slice_train_and_val
def slice_train_and_val(data, split_idx):
    """Split a 1D token-id array into (train, val) at split_idx."""
    # TODO: return (data[:split_idx], data[split_idx:])
    train = data[:split_idx]
    val = data[split_idx:]
    return train, val

# Step 38 - pick_block_size
def pick_block_size(default_size):
    """Return the context length (block_size) for training windows."""
    # TODO: return an integer block size, at least 1, derived from default_size
    if default_size < 1:
        return 1
    return default_size

# Step 39 - slice_x_at_offset
import numpy as np

def slice_x_at_offset(data, i, block_size):
    """Return the input window data[i : i + block_size]."""
    # TODO: extract a single input window of length block_size starting at index i
    return data[i: i + block_size]

# Step 40 - slice_y_at_offset
import numpy as np

def slice_y_at_offset(data, i, block_size):
    """Return the target window of length block_size starting at i+1."""
    # TODO: extract the target window Y = data[i+1 : i+1+block_size] shifted by one.
    return data[i+1: i+1+block_size]

# Step 41 - sample_random_batch_offsets
def sample_random_batch_offsets(data_len, block_size, batch_size, rng):
    """Sample batch_size random valid starting offsets for (block_size+1)-windows."""
    # TODO: sample batch_size offsets in the valid range for a (block_size+1)-window.
    max_start = data_len - block_size
    if max_start <= 0:
        raise ValueError("data_len must be greater than block_size")
    return rng.integers(low=0, high=max_start, size=batch_size)

# Step 42 - stack_x_batch
import numpy as np

def stack_x_batch(data, offsets, block_size):
    """Stack per-offset X windows into a 2D batch matrix of shape (B, block_size)."""
    # TODO: for each offset, take a length-block_size slice of data and stack them as rows
    offsets = np.asarray(offsets)
    batch_size = len(offsets)
    res = []
    for i in offsets:
        res.append(data[i:i+block_size])
    res = np.asarray(res)
    return res

# Step 43 - stack_y_batch
import numpy as np

def stack_y_batch(data, offsets, block_size):
    """Stack per-offset Y windows into a 2D (B, block_size) target matrix."""
    # TODO: for each offset, take the length-block_size slice starting at i+1 and stack rows
    offsets = np.asarray(offsets)
    batch_size = len(offsets)
    res = []
    for i in offsets:
        res.append(data[i+1:i+1+block_size])
    res = np.asarray(res)
    return res

# Step 44 - get_batch
def get_batch(data, block_size, batch_size, rng):
    # TODO: package one training batch (X, Y) of shape (batch_size, block_size) from data using rng.
    offsets = sample_random_batch_offsets(len(data), block_size, batch_size, rng)
    x_batch = stack_x_batch(data, offsets, block_size)
    y_batch = stack_y_batch(data, offsets, block_size)
    return x_batch, y_batch

# Step 45 - allocate_count_matrix
import numpy as np

def allocate_count_matrix(vocab_size):
    """Allocate a (V, V) integer zero matrix for bigram counts."""
    # TODO: return a (vocab_size, vocab_size) integer array of zeros.
    return np.zeros((vocab_size, vocab_size), dtype = np.int64)

# Step 46 - loop_fill_counts
import numpy as np

def loop_fill_counts(n_matrix, data):
    """Increment n_matrix[curr, next] for every consecutive pair in data."""
    # TODO: walk consecutive (current, next) pairs in data and add 1 to the matching cell
    for i in range(len(data)-1):
        n_matrix[data[i], data[i+1]] += 1
    return n_matrix

# Step 47 - vectorize_counts_add_at
import numpy as np

def vectorize_counts_add_at(vocab_size, data):
    """Build (V, V) bigram counts from a 1D id array using vectorized scatter-add."""
    # TODO: allocate counts, then scatter-add 1 at each (data[:-1], data[1:]) pair
    counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
    np.add.at(counts, (data[:-1], data[1:]), 1)
    return counts

# Step 48 - add_one_smoothing
import numpy as np

def add_one_smoothing(n_matrix):
    """Return n_matrix with every entry incremented by 1 (Laplace smoothing)."""
    # TODO: apply +1 Laplace smoothing to the bigram count matrix
    return n_matrix + 1

# Step 49 - row_sums_of_counts
def row_sums_of_counts(n_matrix):
    """Return per-row sums of n_matrix with shape (V, 1)."""
    # TODO: compute per-row sums of the count matrix as a column vector for normalization.
    sum_matrix = np.sum(n_matrix, axis=1, keepdims=True)
    return sum_matrix

# Step 50 - normalize_counts_to_probs
def normalize_counts_to_probs(n_matrix):
    """Normalize a (V, V) count matrix into a row-stochastic probability matrix."""
    # TODO: divide each row of n_matrix by its row sum to produce probabilities
    sum_matrix = row_sums_of_counts(n_matrix)
    return n_matrix / sum_matrix

# Step 51 - sample_next_token
def sample_next_token(p_matrix, current_id, rng):
    """Sample the next token id from P[current_id] using rng."""
    # TODO: draw one categorical sample from the row of p_matrix at current_id
    probs = p_matrix[current_id]
    return int(rng.choice(len(probs), p=probs))

# Step 52 - generate_sequence
def generate_sequence(p_matrix, start_id, length, rng):
    """Autoregressively sample `length` token ids from a bigram matrix, starting with `start_id`."""
    # TODO: build a length-L int array starting at start_id, then sample each next id from p_matrix
    res = []
    res.append(start_id)
    curr = start_id
    for _ in range(length-1):
        next = sample_next_token(p_matrix, curr, rng)
        res.append(next)
        curr=next
    res = np.asarray(res)
    return res

# Step 53 - decode_generated_sequence
def decode_generated_sequence(ids, itos):
    """Decode a generated 1D array/list of token ids into a string via itos."""
    # TODO: turn ids into a readable string using itos
    str = ""
    for i in ids:
        str += itos[i]
    return str

# Step 54 - log_prob_of_pair
def log_prob_of_pair(p_matrix, current_id, next_id):
    """Return the log probability of a single (current, next) bigram."""
    # TODO: pick out P[current_id, next_id] and return its natural log
    return array_log(index_element(p_matrix, current_id, next_id))

# Step 55 - sum_negative_log_probs
def sum_negative_log_probs(p_matrix, data):
    # TODO: sum the negative log probabilities of all consecutive bigrams in data
    res = 0
    for i in range(len(data) - 1):
        res += log_prob_of_pair(p_matrix, data[i], data[i+1])
    return res * (-1)

# Step 56 - average_nll
def average_nll(p_matrix, data):
    # TODO: return mean negative log likelihood per bigram over consecutive pairs in data.
    T = len(data)
    return 1/(T-1) * sum_negative_log_probs(p_matrix, data)

# Step 57 - initialize_w_random
import numpy as np

def initialize_w_random(vocab_size, rng):
    """Return a (vocab_size, vocab_size) float64 matrix of N(0,1) samples drawn from rng."""
    # TODO: sample a (vocab_size, vocab_size) array of standard normal values using rng
    W = rng.normal(loc=0, scale=1, size=(vocab_size, vocab_size))
    return W

# Step 58 - scale_w_small
import numpy as np

def scale_w_small(w_matrix, scale):
    """Return w_matrix scaled by the given small factor."""
    # TODO: return a new array equal to w_matrix multiplied by scale
    return w_matrix * scale

# Step 59 - one_hot_encode_batch
import numpy as np

def one_hot_encode_batch(ids, vocab_size):
    """Convert a 1D array of token ids into a (N, vocab_size) one-hot matrix."""
    # TODO: allocate an (N, vocab_size) zero matrix and set one 1 per row at ids[i]
    one_hot_matrix  = np.zeros((len(ids), vocab_size), dtype=np.float32)
    for i in range(len(ids)):
        one_hot_matrix[i][ids[i]] = 1.0
    return one_hot_matrix

# Step 60 - forward_logits_onehot
def forward_logits_onehot(onehot, w_matrix):
    # TODO: compute logits for the neural bigram model as the matrix product of one-hot inputs and W.
    return matmul(onehot, w_matrix)

# Step 61 - observe_lookup_equivalence
import numpy as np

def observe_lookup_equivalence(w, ids):
    """Show that one-hot @ W equals W[ids] for a small example.
    Returns a dict with keys 'onehot_result' and 'index_result'.
    """
    # TODO: compute logits two ways and return both in a dict
    onehot_result = one_hot_encode_batch(ids, w.shape[0])
    index_result = forward_logits_onehot(onehot_result, w)
    return {
        'onehot_result': onehot_result @ w,
        'index_result': index_result
    }

# Step 62 - forward_logits_lookup
def forward_logits_lookup(w, ids):
    """Return logits (B, V) by gathering rows of w at positions ids."""
    # TODO: return the logits for a batch of token ids by direct row lookup into W.
    logits = []
    for i in range(len(ids)):
        logits.append(w[ids[i]])
    logits = np.asarray(logits)
    return logits

# Step 63 - logits_to_probs_rowwise
def logits_to_probs_rowwise(logits):
    # TODO: convert a (B, V) logits matrix into a row-wise probability matrix
    probs = stable_softmax_2d_rowwise(logits)
    return probs

# Step 64 - gather_correct_token_probs
def gather_correct_token_probs(probs, targets):
    """Return probs[i, targets[i]] for each i, shape (B,)."""
    # TODO: pick out the probability assigned to the correct next token for each batch row
    res = []
    for i in range (len(targets)):
        res.append(probs[i, targets[i]])
    res = np.asarray(res)
    return res

# Step 65 - cross_entropy_loss
import numpy as np

def cross_entropy_loss(probs, targets):
    """Mean negative log-likelihood over a batch."""
    # TODO: gather correct-token probs, take log, average the negatives
    res = gather_correct_token_probs(probs, targets)
    cel = - 1/(len(targets)) * np.sum(array_log(res))
    return cel

# Step 66 - derive_dlogits_on_paper
def derive_dlogits_on_paper():
    """Return a string summarizing the derivation of dL/dlogits for mean cross-entropy."""
    return (
        "Let z be the logits, p = softmax(z), and y = onehot(targets). "
        "The mean cross-entropy loss is L = -(1/B) * sum(y * log(p)). "
        "Substituting softmax gives L = (1/B) * sum over samples of "
        "[log(sum(exp(z))) - sum(y * z)]. "
        "Differentiating with respect to each logit gives "
        "dL/dz_ij = (p_ij - y_ij) / B. "
        "Therefore, dL/dlogits = (probs - onehot(targets)) / B"
    )

# Step 67 - compute_dlogits
def compute_dlogits(probs, targets):
    """Gradient of mean cross-entropy w.r.t. logits. probs: (B,V), targets: (B,)."""
    # TODO: return dL/dlogits of shape (B, V) averaged over the batch.
    B = len(targets)
    for i in range(len(targets)):
        for j in range(probs.shape[-1]):
            if j == targets[i]:
                probs[i][j] -= 1
    return probs / B

# Step 68 - derive_dw_on_paper
def derive_dw_on_paper():
    """Return a short written derivation of dL/dW for the lookup-as-matmul forward."""
    return (
        "Forward: logits = onehot(ids) @ W, equivalently logits[b] = W[ids[b]].\n"
        "Shapes: ids (B,), onehot O (B, V), W (V, D), logits (B, D), dlogits (B, D).\n"
        "Chain rule: dL/dW = O.T @ dlogits, shape (V, D).\n"
        "Since O has a single 1 per row at column ids[b], O.T @ dlogits sums rows of dlogits into rows of dW.\n"
        "Row v of dW equals the sum of dlogits[b] over all b with ids[b] == v.\n"
        "Implementation: scatter-add dlogits rows into dW at indices ids.\n"
    )

# Step 69 - compute_dw_scatter_add
import numpy as np

def compute_dw_scatter_add(ids, dlogits, vocab_size):
    """Scatter-add dlogits rows into dW at positions given by ids."""
    # TODO: build a (vocab_size, vocab_size) dW and accumulate dlogits[b] into row ids[b].
    dW = np.zeros((vocab_size, dlogits.shape[-1]), dtype=dlogits.dtype)
    ids = ids.T
    np.add.at(dW,ids , dlogits)
    return dW

# Step 70 - sgd_update_w
import numpy as np

def sgd_update_w(w, dw, learning_rate):
    """Apply one SGD step: return w - learning_rate * dw as a new array."""
    # TODO: subtract the scaled gradient from the weights and return the new matrix
    w = w - learning_rate * dw
    return w

# Step 71 - run_one_training_step
def run_one_training_step(w, ids, targets, learning_rate):
    """Run forward, loss, backward, and SGD update once. Return {'w': new_w, 'loss': float}."""
    # TODO: chain the upstream forward/loss/backward/update helpers into one step
    logits = forward_logits_lookup(w, ids)
    probs = logits_to_probs_rowwise(logits)
    cel = cross_entropy_loss(probs, targets)
    dlogits = compute_dlogits(probs, targets)
    dw = compute_dw_scatter_add(ids, dlogits, w.shape[-1])
    w = sgd_update_w(w, dw, learning_rate)
    return {
        "w": w, 
        "loss": cel
    }

# Step 72 - train_neural_bigram_loop
def train_neural_bigram_loop(w, data, block_size, batch_size, learning_rate, num_steps, log_every):
    """Run the neural bigram training loop and return {'w', 'loss_history'}."""
    # TODO: repeatedly sample a batch, run one training step, and log loss every log_every steps
    rng = np.random.default_rng(seed=42)
    history_loss = []
    for step in range(num_steps):
        x_batch, y_batch = get_batch(data, block_size, batch_size, rng)
        x_batch = x_batch.reshape(-1)
        y_batch = y_batch.reshape(-1)
        res = run_one_training_step(w, x_batch, y_batch, learning_rate)
        if step % log_every == 0:
            history_loss.append(res['loss'])
        w = res['w']
    return {
        'w': w,
        'loss_history': history_loss
    }

# Step 73 - sample_from_neural_bigram
def sample_from_neural_bigram(w, start_id, num_tokens, itos):
    """Generate a string by repeatedly sampling from softmax of W[id]."""
    # TODO: starting from start_id, sample num_tokens new ids and decode the full sequence...
    rng = np.random.default_rng(seed=42)
    curr = start_id
    generated = [start_id]
    for _ in range(num_tokens):
        logits = forward_logits_lookup(w, [curr])
        probs = logits_to_probs_rowwise(logits)[0]
        next_id = rng.choice(len(probs), p = probs)
        curr = next_id
        generated.append(next_id)
    return decode_ids(generated, itos)

# Step 74 - linear_forward
def linear_forward(x, w):
    # TODO: compute Y = X @ W and return {'y': Y, 'cache': {'x': x, 'w': w}}.
    Y = x @ w 
    return {
        'y': Y,
        'cache': {'x':x, 'w':w}
    }

# Step 75 - derive_dx_on_paper
def derive_dx_on_paper():
    """Return notes deriving dL/dX = dY @ W.T for Y = X @ W."""
    return (
        "Y = X @ W\n"
        "dL/dX = dY @ W.T\n"
        "shapes: X (B, In), W (In, Out), dY (B, Out) -> dL/dX (B, In)\n"
    )

# Step 76 - derive_linear_dw_on_paper
def derive_linear_dw_on_paper():
    """Return a string with the derivation of dL/dW for Y = X @ W."""
    return (
        "Let Y = X @ W and dY = dL/dY.\n"
        "X has shape (B, D_in).\n"
        "W has shape (D_in, D_out).\n"
        "Y and dY have shape (B, D_out).\n"
        "Each element Y[i, j] = sum_k X[i, k] * W[k, j].\n"
        "By the chain rule, dL/dW[k, j] = sum_i X[i, k] * dY[i, j].\n"
        "The shape of dW is (D_in, D_out), matching W.\n"
        "Therefore, dL/dW = X.T @ dY"
    )

# Step 77 - linear_backward_dx
def linear_backward_dx(dy, cache):
    # TODO: compute the gradient of the loss w.r.t. the linear layer input X given dy and cache
    return np.matmul(dy, cache['w'].T)

# Step 78 - linear_backward_dw
def linear_backward_dw(dy, cache):
    """Return dL/dW for a linear layer Y = X @ W."""
    # TODO: compute the weight gradient using x from cache and the upstream dy
    return np.matmul(cache['x'].T, dy)

# Step 79 - bias_add_forward
def bias_add_forward(x, b):
    """Add bias vector b (D,) to every row of x (B, D).

    Returns {'y': ndarray (B, D), 'cache': {'b_shape': tuple}}.
    """
    # TODO: add b to each row of x and cache b's shape for the backward pass
    x = np.add(x, b)
    return {
        'y': x,
        'cache': {"b_shape":b.shape}
    }

# Step 80 - bias_add_backward_db
def bias_add_backward_db(dy, cache):
    """Compute db from upstream gradient dy for y = x + b."""
    # TODO: sum the upstream gradient over the batch dimension to get db of shape (D,)
    return np.sum(dy, axis=0)

# Step 81 - relu_forward
def relu_forward(x):
    """Apply elementwise ReLU and cache the input for backward.

    Returns a dict with keys 'y' (activated array) and 'cache' (dict with 'x').
    """
    # TODO: apply elementwise ReLU and cache the input for backward.
    y = np.maximum(x, 0)
    return {
        'y': y,
        'cache': {'x': x}
    }

# Step 82 - relu_backward
def relu_backward(dy, cache):
    """Backward pass for ReLU. cache['x'] holds the original input."""
    # TODO: return dx with gradient zeroed where the cached input was non-positive.
    x = cache["x"] 
    dx = dy * (x > 0)
    return dx

# Step 83 - softmax_cross_entropy_backward
def softmax_cross_entropy_backward(probs, targets):
    """Return dL/dlogits for mean cross-entropy with softmax probs."""
    # TODO: produce the (B, V) gradient of mean cross-entropy w.r.t. logits.
    return compute_dlogits(probs, targets)

# Step 84 - layernorm_forward_mean
import numpy as np

def layernorm_forward_mean(x):
    """Return the per-row mean of x with shape (B, 1)."""
    # TODO: compute the per-row mean of x, preserving the reduced axis as size 1
    D = x.shape[-1]
    return sum_keepdims(x, -1) / D

# Step 85 - layernorm_forward_variance
import numpy as np

def layernorm_forward_variance(x, mean):
    """Compute the per-row (biased) variance of x given its per-row mean.

    Args:
        x: ndarray of shape (B, D).
        mean: ndarray of shape (B, 1), the per-row mean of x.

    Returns:
        var: ndarray of shape (B, 1), the per-row variance.
    """
    # TODO: compute per-row variance using mean and return a (B, 1) array
    D = x.shape[-1]
    var = 1/D * sum_keepdims((x - mean)**2, axis=-1)
    return var

# Step 86 - layernorm_forward_normalize
import numpy as np

def layernorm_forward_normalize(x, mean, var, eps):
    """Normalize each row of x to zero mean and unit variance."""
    # TODO: subtract the per-row mean and divide by sqrt(var + eps)
    return (x - mean) / np.sqrt(var + eps)

# Step 87 - layernorm_forward_affine
def layernorm_forward_affine(x, gamma, beta, eps):
    """Run LayerNorm forward over rows of x with affine params gamma, beta."""
    # TODO: normalize each row to zero mean / unit variance, then apply gamma and beta.
    mean = layernorm_forward_mean(x)
    var = layernorm_forward_variance(x, mean)
    x_normalize = layernorm_forward_normalize(x, mean, var, eps)
    y = gamma * x_normalize + beta
    return  {
        "y": y,
        "cache": {"eps": eps, "gamma": gamma, "mean": mean, "var": var, "x": x, "x_hat": x_normalize}
    }

# Step 88 - layernorm_backward_subtract_mean
import numpy as np

def layernorm_backward_subtract_mean(dy, cache):
    """Gradient through y = x - mean(x, axis=1, keepdims=True).

    dy: (B, D) upstream gradient w.r.t. the centered output.
    cache: dict with keys 'x' (B, D) and 'mean' (B,).
    Returns dx of shape (B, D).
    """
    # TODO: compute the gradient contribution of the subtract-mean op
    dx = dy - np.mean(dy, axis=-1, keepdims=True)
    return dx

# Step 89 - layernorm_backward_divide_std
def layernorm_backward_divide_std(dy, cache):
    """Propagate dy through the divide-by-std step of LayerNorm."""
    # TODO: propagate the upstream gradient through the divide-by-std step of LayerNorm
    dstd = (dy / np.sqrt(cache["var"] + cache["eps"]))
    return dstd

# Step 90 - layernorm_backward_full
import numpy as np

def layernorm_backward_full(dy, cache):
    """Full LayerNorm backward. Return {'dx', 'dgamma', 'dbeta'}."""

    c = cache["x"] - cache["mean"]
    D = cache["x"].shape[-1]
    dx_hat = dy * cache["gamma"]

    dgamma = np.sum(cache["x_hat"] * dy, axis=0)
    dbeta = np.sum(dy, axis=0)
    std = np.sqrt(cache["var"] + cache["eps"])
    d_1 = dx_hat / std
    d_std = -np.sum(
        dx_hat * c / std**2,
        axis=-1,
        keepdims=True
    )
    d_var = d_std / (2 * std)
    d2 = d_var * 2 * c / D
    dc = d_1 + d2
    dx = -np.sum(dc, axis=-1, keepdims=True) / D + dc
    return {
        "dx": dx,
        "dgamma": dgamma,
        "dbeta": dbeta
    }

# Step 91 - layernorm_backward_implementation
def layernorm_backward_implementation(d_out, cache):
    # TODO: return {'dx', 'dgamma', 'dbeta'} gradients for LayerNorm given d_out and the forward cache.
    return layernorm_backward_full(d_out, cache)

# Step 92 - create_token_embedding
def create_token_embedding(vocab_size, d_model, scale=0.02):
    """Initialize the token embedding matrix E of shape (vocab_size, d_model)."""
    # TODO: return a (vocab_size, d_model) array of small random values controlled by scale
    E = np.random.randn(vocab_size, d_model) * scale
    return E

# Step 93 - token_embedding_forward
def token_embedding_forward(token_ids, embedding_matrix):
    """Look up token embeddings for a batch of integer token ids.

    Inputs:
        token_ids: ndarray of shape (B, T), dtype int
        embedding_matrix: ndarray of shape (V, d_model)
    Returns:
        out: ndarray of shape (B, T, d_model)
        cache: dict with keys 'token_ids', 'vocab_size'
    """
    # TODO: look up the embedding row for each token id and build the cach
    vocab_size, d_model = embedding_matrix.shape
    B, T = token_ids.shape
    out = embedding_matrix[token_ids]
    cache = {
        'token_ids': token_ids,
        'vocab_size': vocab_size
    }
    return out, cache

# Step 94 - token_embedding_backward
import numpy as np

def token_embedding_backward(d_out, cache):
    # TODO: scatter-add d_out into a (vocab_size, d_model) dE using cache['token_ids'].
    ids = cache["token_ids"]
    B, T, d_model = d_out.shape
    dE = np.zeros((cache["vocab_size"], d_model))
    for i in range(B):
        for j in range(T):
            dE[ids[i][j]] += d_out[i][j]
    return dE

# Step 95 - create_positional_embedding
def create_positional_embedding(block_size, d_model, scale=0.02):
    """Initialize the learned positional embedding matrix P of shape (block_size, d_model)."""
    # TODO: build a (block_size, d_model) matrix of small random values scaled by `scale`
    matrix = make_2d_random(block_size, d_model, 42)
    return scale_w_small(matrix, scale)

# Step 96 - slice_positional_embedding
import numpy as np

def slice_positional_embedding(positional_matrix, seq_len):
    """Return the first seq_len rows of the positional embedding matrix."""
    # TODO: return the leading seq_len rows of positional_matrix as a (seq_len, d_model) array.
    return positional_matrix[:seq_len, :]

# Step 97 - add_token_and_positional_embeddings
def add_token_and_positional_embeddings(token_emb, pos_emb):
    """Sum token embeddings (B,T,d_model) and positional embeddings (T,d_model)."""
    # TODO: combine token and positional embeddings into a single (B,T,d_model) tensor
    return np.add(token_emb, pos_emb)

# Step 98 - embedding_sum_backward
def embedding_sum_backward(d_out):
    """Backprop through H = token_emb + pos_emb (with broadcasting over batch)."""
    # TODO: route d_out to both branches, reducing over the batch axis for pos_emb.
    d_token_emb = d_out 
    d_pos_emb = sum_axis0(d_out)
    grads = {
        'd_token_emb': d_token_emb,
        'd_pos_emb': d_pos_emb
    }
    return grads

# Step 99 - create_qkv_projections
def create_qkv_projections(d_model, d_head, scale=0.02):
    # TODO: return a dict with 'Wq','Wk','Wv', each of shape (d_model, d_head)
    Wq = make_2d_random(d_model, d_head, 0) 
    Wq = scale_w_small(Wq, scale)
    Wk = make_2d_random(d_model, d_head, 1) 
    Wk = scale_w_small(Wk, scale)
    Wv = make_2d_random(d_model, d_head, 2)
    Wv = scale_w_small(Wv, scale)
    params = {
        'Wq': Wq,
        'Wk': Wk,
        'Wv': Wv
    }
    return params

# Step 100 - compute_query
import numpy as np

def compute_query(x, w_q):
    """Project x (B, T, d_model) into queries Q (B, T, d_head) using w_q."""
    # TODO: project x into the query space using w_q
    return np.matmul(x, w_q)

# Step 101 - compute_key
def compute_key(x, w_k):
    """Project x through Wk to get keys K of shape (B, T, d_head)."""
    # TODO: project the (B, T, d_model) input through w_k to produce (B, T, d_head) keys.
    return np.matmul(x, w_k)

# Step 102 - compute_value
def compute_value(x, w_v):
    # TODO: project x of shape (B, T, d_model) by w_v of shape (d_model, d_head)
    return np.matmul(x, w_v)

# Step 103 - compute_attention_scores
import numpy as np

def compute_attention_scores(q, k):
    """Return raw attention scores Q @ K^T with shape (B, T, T)."""
    # TODO: compute raw attention scores Q @ K^T per batch element
    
    attention_scores = q @ k.mT
    return attention_scores

# Step 104 - scale_attention_scores
import numpy as np

def scale_attention_scores(scores, d_head):
    """Rescale (B, T, T) attention scores by a function of d_head."""
    # TODO: rescale the scores so their variance does not grow with d_head.
    return scores / np.sqrt(d_head)

# Step 105 - build_causal_mask
import numpy as np

def build_causal_mask(seq_len):
    """Return a (seq_len, seq_len) boolean lower-triangular mask."""
    # TODO: build a (T, T) boolean mask where True marks allowed (query, key) pairs
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))

# Step 106 - apply_causal_mask
import numpy as np

def apply_causal_mask(scaled_scores, causal_mask):
    """Replace future positions in scaled_scores with -inf using causal_mask."""
    # TODO: return a (B,T,T) array where positions with causal_mask False are -inf...
    return np.where(causal_mask,scaled_scores, -np.inf)

# Step 107 - softmax_attention_weights
import numpy as np

def softmax_attention_weights(masked_scores):
    """Row-wise stable softmax over the last axis of (B, T, T) scores."""
    # TODO: apply numerically stable softmax along the last axis of masked_scores
    masked_scores = masked_scores - np.max(masked_scores, axis=-1, keepdims=True)
    stable_softmax = np.exp(masked_scores) / np.sum(np.exp(masked_scores), axis=-1, keepdims=True)
    return stable_softmax

# Step 108 - attention_weighted_values
import numpy as np

def attention_weighted_values(attn, v):
    """Combine attention weights with values: out = attn @ V.

    attn: (B, T, T) softmaxed attention weights
    v:    (B, T, d_head) value vectors
    returns: (B, T, d_head)
    """
    # TODO: mix the value vectors using the attention weights
    return np.matmul(attn, v)

# Step 109 - apply_output_projection
import numpy as np

def apply_output_projection(attn_out, w_o):
    """Project attention output (B,T,d_head) through Wo (d_head,d_model)."""
    # TODO: return attn_out projected through w_o to shape (B, T, d_model)
    return np.matmul(attn_out, w_o)

# Step 110 - output_projection_backward
def output_projection_backward(d_proj, cache):
    """Backprop through proj = attn_out @ w_o. Return {'d_attn_out', 'dw_o'}."""
    # TODO: backprop through proj = attn_out @ w_o, return gradients for attn_out and w_o
    dw_o= np.sum(cache["attn_out"].mT @ d_proj, axis=0)
    d_attn_out = d_proj @ cache["w_o"].T
    return {
        'd_attn_out': d_attn_out,
        'dw_o': dw_o
    }

# Step 111 - attention_value_backward
import numpy as np

def attention_value_backward(d_attn_out, cache):
    """Backprop through out = attn @ V.

    d_attn_out: (B, T, d_head) upstream gradient w.r.t. attention output.
    cache: dict with 'attn' of shape (B, T, T) and 'v' of shape (B, T, d_head).
    Returns dict with 'd_attn' (B, T, T) and 'd_v' (B, T, d_head).
    """
    # TODO: backprop through out = attn @ V to obtain gradients for attn and V.
    d_v = cache["attn"].mT @ d_attn_out
    d_attn = d_attn_out @ cache["v"].mT
    return {
        "d_attn": d_attn,
        "d_v": d_v
    }

# Step 112 - masked_softmax_backward
import numpy as np

def masked_softmax_backward(d_attn, cache):
    """Backprop through the masked row-wise softmax.

    d_attn: ndarray of shape (B, T, T) -- gradient w.r.t. attention weights.
    cache: dict with 'attn' (B,T,T) and 'causal_mask' (T,T) boolean.
    Returns d_masked_scores of shape (B, T, T).
    """
    # TODO: propagate the softmax Jacobian per row and zero out masked positions.
    d_masked_scores = cache["attn"] * (d_attn - np.sum(cache["attn"] * d_attn, axis=-1, keepdims=True))
    return d_masked_scores

# Step 113 - scale_scores_backward
import numpy as np

def scale_scores_backward(d_scaled_scores, d_head):
    """Backprop through the 1/sqrt(d_head) attention score scaling."""
    # TODO: propagate d_scaled_scores back through the sqrt(d_head) scaling
    d_scores = d_scaled_scores / np.sqrt(d_head)
    return d_scores

# Step 114 - qk_scores_backward
import numpy as np

def qk_scores_backward(d_scores, cache):
    """Backprop through scores = Q @ K^T.

    d_scores: (B, T, T)
    cache: dict with 'q' and 'k', each (B, T, d_head)
    returns: {'d_q': (B, T, d_head), 'd_k': (B, T, d_head)}
    """
    # TODO: backprop scores = Q @ K^T to obtain gradients for Q and K
    d_q = d_scores @ cache["k"]
    d_k = d_scores.mT @ cache["q"]
    return {
        "d_q": d_q,
        "d_k": d_k
    }

# Step 115 - qkv_projection_backward
def qkv_projection_backward(d_q, d_k, d_v, cache):
    # TODO: backprop through Q=x@Wq, K=x@Wk, V=x@Wv to get dx and dw_q, dw_k, dw_v.
    dw_q = np.sum(cache["x"].mT @ d_q, axis=0) 
    dw_k = np.sum(cache["x"].mT @ d_k, axis=0) 
    dw_v = np.sum(cache["x"].mT @ d_v, axis=0)
    dx = d_q @ cache["w_q"].T + d_k @ cache["w_k"].T + d_v @ cache["w_v"].T
    return {
        "dx": dx,
        "dw_q": dw_q,
        "dw_k": dw_k,
        "dw_v": dw_v
    }

# Step 116 - choose_attention_head_config
def choose_attention_head_config(d_model, n_heads):
    """Return a config dict {'n_heads', 'd_head', 'd_model'} for multi-head attention."""
    # TODO: split d_model into n_heads equal-sized d_head chunks and return the config dict
    if d_model % n_heads != 0:
        raise ValueError("divide zero")
    d_head = d_model // n_heads

    return {
        "n_heads": n_heads,
        "d_head": d_head,
        "d_model": d_model
    }

# Step 117 - create_multihead_qkv_projections
def create_multihead_qkv_projections(d_model, scale=0.02):
    """Initialize Wq, Wk, Wv as (d_model, d_model) matrices for multi-head attention."""
    # TODO: build a dict with keys 'Wq', 'Wk', 'Wv', each a scaled (d_model, d_model) random matrix
    Wq = make_2d_random(d_model, d_model, 0) * scale 
    Wk = make_2d_random(d_model, d_model, 1) * scale 
    Wv = make_2d_random(d_model, d_model, 2) * scale 
    return {
        "Wq": Wq,
        "Wk": Wk,
        "Wv": Wv
    }

# Step 118 - create_multihead_output_projection
def create_multihead_output_projection(d_model, scale=0.02):
    """Initialize Wo of shape (d_model, d_model) for multi-head attention output projection."""
    # TODO: build a (d_model, d_model) random matrix and scale it down by `scale`.
    Wo = make_2d_random(d_model, d_model, 0) * scale 
    return Wo

# Step 119 - reshape_to_heads
import numpy as np

def reshape_to_heads(x, n_heads, d_head):
    """Reshape (B, T, d_model) into (B, T, n_heads, d_head)."""
    # TODO: split the last dimension of x into n_heads chunks of size d_head
    B, T, d_model = x.shape
    x = x.reshape(B, T, n_heads, d_head)
    return x

# Step 120 - transpose_heads_to_front
import numpy as np

def transpose_heads_to_front(x_heads):
    """Transpose (B, T, n_heads, d_head) to (B, n_heads, T, d_head)."""
    # TODO: move the heads axis in front of the time axis
    return x_heads.swapaxes(1, 2)

# Step 121 - get_multihead_n_heads
def get_multihead_n_heads(config):
    # TODO: return the number of attention heads stored in the multi-head config dict.
    return config["n_heads"]

# Step 122 - get_multihead_sequence_length
import numpy as np

def get_multihead_sequence_length(x):
    """Return T from x of shape (B, T, d_model)."""
    # TODO: return the sequence length T from the (B, T, d_model) tensor.
    return x.shape[1]

# Step 123 - compute_d_head
def compute_d_head(d_model, n_heads):
    # TODO: return the per-head dimension d_head for multi-head attention.
    if d_model % n_heads != 0:
        raise ValueError("divide zero")
    d_head = d_model // n_heads
    return d_head

# Step 124 - multihead_masked_softmax_scores
def multihead_masked_softmax_scores(scores, mask):
    """Apply causal mask and row-wise softmax to multi-head attention scores.

    Args:
        scores: ndarray of shape (B, n_heads, T, T)
        mask:   ndarray of shape (T, T), True where positions are kept

    Returns:
        weights: ndarray of shape (B, n_heads, T, T)
    """
    # TODO: mask future positions then row-wise softmax over the last axis
    logits = apply_causal_mask(scores, mask)
    B, n_heads, T, T = scores.shape
    weights = stable_softmax_2d_rowwise(logits.reshape(-1, T))
    return weights.reshape(B, n_heads, T, T)

# Step 125 - multihead_weighted_sum
import numpy as np

def multihead_weighted_sum(weights, v_heads):
    """Compute per-head attention output as weights @ V across all heads."""
    # TODO: combine attention weights with values across heads
    return np.matmul(weights, v_heads)

# Step 126 - transpose_heads_to_back
def transpose_heads_to_back(x_heads):
    # TODO: move the heads axis back so the result has shape (B, T, n_heads, d_head).
    return x_heads.swapaxes(1, 2)

# Step 127 - get_multihead_output_sequence_length
def get_multihead_output_sequence_length(x_heads_back):
    """Return T from a (B, T, n_heads, d_head) tensor."""
    # TODO: read the sequence-length dimension from x_heads_back's shape
    return x_heads_back.shape[1]

# Step 128 - merge_heads_to_d_model
import numpy as np

def merge_heads_to_d_model(x_heads_back):
    """Reshape (B, T, n_heads, d_head) into (B, T, d_model)."""
    # TODO: collapse the last two axes into a single d_model axis
    B, T, n_heads, d_head = x_heads_back.shape
    return x_heads_back.reshape(B, T, -1)

# Step 129 - multihead_output_projection_forward
def multihead_output_projection_forward(merged, w_out, b_out):
    """Project the merged multi-head output through the output linear layer.

    Inputs:
      merged: (B, T, d_model)
      w_out:  (d_model, d_model)
      b_out:  (d_model,)
    Returns dict with keys {'out', 'cache'}; cache holds {'merged', 'w_out'}.
    """
    # TODO: project merged through w_out, add b_out, and stash inputs in the cache.
    out = linear_forward(merged, w_out)
    res = bias_add_forward(out["y"], b_out)
    return {
      "out": res["y"],
      "cache": {"merged": merged, "w_out": w_out}
    }

# Step 130 - multihead_reshape_transpose_backward
def multihead_reshape_transpose_backward(d_merged, shape_info):
    """Invert merge_heads_to_d_model to recover (B, n_heads, T, d_head) gradients."""
    # TODO: undo the merge/transpose/reshape chain from the forward pass
    B, T, d_model = d_merged.shape
    res = d_merged.reshape(B, T, shape_info["n_heads"], -1).transpose(0, 2, 1, 3)
    return res

# Step 131 - ffn_linear_one_forward
def ffn_linear_one_forward(x, w1, b1):
    """First FFN linear: lift (B, T, d_model) up to (B, T, d_ff) and add bias."""
    # TODO: apply the first FFN linear that expands d_model to d_ff
    h1 = x @ w1 + b1
    return {
        "h1": h1,
        "cache": {"w1": w1, "x": x}
    }

# Step 132 - ffn_activation_forward
def ffn_activation_forward(h1):
    """Apply ReLU to FFN hidden pre-activations.

    Args:
        h1: ndarray of shape (B, T, d_ff)

    Returns:
        a1: ndarray of shape (B, T, d_ff)
        cache: dict with key 'h1'
    """
    # TODO: apply ReLU activation in the FFN hidden layer and cache h1
    a1 = np.maximum(h1, 0)
    cache = {
        "h1": h1
    }
    return a1, cache

# Step 133 - ffn_linear_two_forward
def ffn_linear_two_forward(a1, w2, b2):
    # TODO: project a1 (B, T, d_ff) down to (B, T, d_model) using w2 and b2, return h2 and cache
    h2 = a1 @ w2 + b2
    return {
        "h2": h2,
        "cache": {"a1": a1, "w2": w2}
    }

# Step 134 - ffn_backward
def ffn_backward(d_out, cache):
    """Backprop through linear2 -> ReLU -> linear1 of the FFN.

    cache keys: 'x', 'w1', 'h1', 'a1', 'w2'.
    Returns dict with keys: 'dx', 'dw1', 'db1', 'dw2', 'db2'.
    """
    # TODO: route d_out back through linear2, ReLU, and linear1 to get input and param grads
    dw2 = (cache["a1"].swapaxes(1, 2) @ d_out).sum(axis=0)
    db2 = np.sum(d_out, axis = (0, 1))
    da1 = d_out @ cache["w2"].T
    dh1 = da1 * (cache["h1"] > 0)
    dw1 = (cache["x"].swapaxes(1, 2) @ dh1).sum(axis=0)
    db1 = np.sum(dh1, axis=(0, 1))
    dx = dh1 @ cache["w1"].T
    return{
        "dx": dx,
        "dw1": dw1,
        "db1": db1,
        "dw2": dw2,
        "db2": db2
    }

# Step 135 - residual_forward
def residual_forward(x, sublayer_out):
    """Return x + sublayer_out for a residual connection."""
    # TODO: add the sublayer output to its input to form a residual connection.
    return np.add(x, sublayer_out)

# Step 136 - residual_backward
def residual_backward(d_y):
    """Backprop through y = x + sublayer_out. Returns (d_x, d_sublayer_out)."""
    # TODO: route the upstream gradient to both branches of the residual add.
    d_x = d_y.copy()
    d_s = d_y.copy()
    return d_x, d_s

# Step 137 - pre_layernorm_sublayer_forward
def pre_layernorm_sublayer_forward(x, ln_params, sublayer_fn, sublayer_params):
    # TODO: apply LayerNorm to x, run sublayer_fn on the result, then residual-add back to x.
    dct = layernorm_forward_affine(x, ln_params["gamma"], ln_params["beta"], ln_params.get("eps",1e-5))
    sublayer_out = sublayer_fn(dct["y"], sublayer_params)
    ln_cache = dct["cache"]
    sublayer_cache = sublayer_out["cache"]
    out = x + sublayer_out["y"]
    return {
        "y": out,
        "cache": {"ln_cache": ln_cache,"sublayer_cache": sublayer_cache, "x": x}
    }

# Step 138 - transformer_block_forward
def transformer_block_forward(x, block_params):
    """Run one pre-LN Transformer block forward.

    Args:
        x: ndarray of shape (B, T, d_model).
        block_params: dict with keys 'ln1', 'attn', 'ln2', 'ffn'.

    Returns:
        dict with 'y' (B, T, d_model) and 'cache' with keys
        'attn_branch' and 'ffn_branch'.
    """
    # TODO: compose pre-LN attention sublayer then pre-LN FFN sublayer with residuals
    def attn_fn(x, params):
        B, T, D = x.shape
        n_heads = params["n_heads"]
        d_head = D // n_heads
        q = x @ params["Wq"]
        k = x @ params["Wk"]
        v = x @ params["Wv"]

        q = q.reshape(B, T, n_heads, d_head)
        k = k.reshape(B, T, n_heads, d_head)
        v = v.reshape(B, T, n_heads, d_head)
        q = q.swapaxes(1, 2)
        k = k.swapaxes(1, 2)
        v = v.swapaxes(1, 2)
        scores = (q @ k.swapaxes(-1, -2)) / np.sqrt(d_head)
        mask = np.tril(np.ones((T, T), dtype=bool))
        scores = np.where(mask, scores, -np.inf)
        exp_scores = np.exp(
            scores - scores.max(axis=-1, keepdims=True)
        )

        weights = exp_scores / exp_scores.sum(
            axis=-1, keepdims=True
        )
        context = weights @ v
        merged = context.swapaxes(1, 2).reshape(B, T, D)
        result = multihead_output_projection_forward(
            merged, params["Wo"], params["bo"]
        )

        return {
            "y": result["out"],
            "cache": result["cache"]
        }
    def ffn_fn(x, params):
        linear1 = ffn_linear_one_forward(x, params["w1"], params["b1"])
        h1 = linear1["h1"]
        a1, _ = ffn_activation_forward(h1)
        linear2 = ffn_linear_two_forward(a1, params["w2"], params["b2"])
        return {
            "y": linear2["h2"],
            "cache": {
                "x": x,
                "w1": params["w1"],
                "h1": h1,
                "a1": a1,
                "w2": params["w2"]
            }
        }
    attn_branch = pre_layernorm_sublayer_forward(x, block_params["ln1"], attn_fn, block_params["attn"])
    ffn_branch = pre_layernorm_sublayer_forward(attn_branch["y"], block_params["ln2"], ffn_fn, block_params["ffn"])
    return {
        "y": ffn_branch["y"],
        "cache": {
            "attn_branch": attn_branch["cache"],
            "ffn_branch": ffn_branch["cache"]
        }
    }

# Step 139 - transformer_block_backward
def transformer_block_backward(d_y, cache, block_params):
    """Backward pass for a pre-LN Transformer block.

    Args:
        d_y: upstream gradient w.r.t. block output, shape (B, T, D).
        cache: dict from transformer_block_forward, with keys 'attn_branch' and 'ffn_branch'.
        block_params: nested dict with keys 'ln1', 'attn', 'ln2', 'ffn'.

    Returns:
        (d_x, grads) where d_x has shape (B, T, D) and grads is a nested dict
        with keys 'ln1', 'ln2', 'attn', 'ffn' mirroring block_params.
    """
    # Tip: recover x from cache['attn_branch']['x'] and call _complete_block_cache(x, block_params)
    # to guarantee every field the backward helpers need is present, no matter what the forward saved.
    # TODO: reverse the FFN branch then the attention branch, summing residual + sublayer gradients
    x = cache["attn_branch"]["x"]
    cache = _complete_block_cache(x, block_params)
    attn_branch = cache["attn_branch"]
    ffn_branch = cache["ffn_branch"]
    dz2, ffn_grads = _ffn_sublayer_backward(
        d_y,
        ffn_branch["sublayer_cache"],
        block_params["ffn"]
    )
    dh1_ffn, d_gamma2, d_beta2 = layernorm_backward_affine(
        dz2,
        ffn_branch["ln_cache"]
    )
    dh1 = d_y + dh1_ffn
    dz1, attn_grads = _attn_sublayer_backward(
        dh1,
        attn_branch["sublayer_cache"],
        block_params["attn"]
    )
    dx_attn, d_gamma1, d_beta1 = layernorm_backward_affine(
        dz1,
        attn_branch["ln_cache"]
    )
    dx = dh1 + dx_attn

    grads = {
        "ln1": {
            "gamma": d_gamma1,
            "beta": d_beta1
        },
        "ln2": {
            "gamma": d_gamma2,
            "beta": d_beta2
        },
        "attn": attn_grads,
        "ffn": ffn_grads
    }

    return dx, grads

# Step 140 - stack_transformer_blocks
import numpy as np

def stack_transformer_blocks(n_layers, d_model, n_heads, d_ff):
    """Build a list of n_layers Transformer block parameter dicts.

    Each block dict has keys 'ln1', 'attn', 'ln2', 'ffn'.
    """
    # TODO: create n_layers initialized block parameter dicts and return them as a list
    blocks = []
    scale = 0.02
    for i in range(n_layers):
        ln1 = {
            "gamma": np.ones(d_model),
            "beta": np.zeros(d_model)
        }
        qkv_proj = create_multihead_qkv_projections(d_model, scale=0.02)
        Wo = create_multihead_output_projection(d_model, scale)
        attn ={
            "Wq": qkv_proj["Wq"],
            "Wk": qkv_proj["Wk"],
            "Wv": qkv_proj["Wv"],
            "Wo": Wo,
            "bo": np.zeros(d_model)
        }
        ln2 = {
            "gamma": np.ones(d_model),
            "beta": np.zeros(d_model)
        }
        ffn = {
            "W1": make_2d_random(d_model, d_ff, 1) * scale,
            "b1": np.zeros(d_ff),
            "W2": make_2d_random(d_ff, d_model, 2) * scale, 
            "b2": np.zeros(d_model)
        }
        block = {
            "ln1": ln1,
            "attn": attn,
            "ln2": ln2,
            "ffn": ffn
        }
        blocks.append(block)
    return blocks

# Step 141 - forward_through_all_blocks
def forward_through_all_blocks(x, blocks):
    """Run x through every Transformer block in order, collecting caches."""
    # TODO: thread x through each block in `blocks`, collecting per-block caches
    caches = []
    for block in blocks:
        res = transformer_block_forward(x, block)
        x = res["y"]
        caches.append(res["cache"])
    return x, caches

# Step 142 - backward_through_all_blocks
def backward_through_all_blocks(d_y, caches, blocks):
    """Backprop through a stack of Transformer blocks.

    Inputs:
      d_y     : (B, T, d_model) upstream gradient at the top of the stack
      caches  : list of per-block forward caches
      blocks  : list of per-block parameter dicts

    Returns:
      d_x        : (B, T, d_model) gradient at the input of the stack
      grads_list : list of per-block parameter-gradient dicts, in block order
    """
    # TODO: walk the blocks in reverse, calling transformer_block_backward each step.
    grads_list = []
    for i in reversed(range(len(blocks))):
      d_x_block, grads = transformer_block_backward(d_y, caches[i], blocks[i])
      d_y=d_x_block
      grads_list.append(grads)
    grads_list.reverse()
    return d_y, grads_list

# Step 143 - final_layernorm_forward
def final_layernorm_forward(x, gamma, beta):
    """Apply LayerNorm to a (B, T, d_model) tensor with affine params gamma, beta.

    Returns (y, cache) where cache has keys 'x', 'mean', 'var', 'x_hat', 'gamma'.
    """
    # TODO: normalize each (b, t) position across the d_model channels, then apply gamma/beta.
    eps = 1e-5

    mean = np.mean(x, axis=-1, keepdims=True)

    var = np.mean((x - mean)**2, axis=-1, keepdims=True)

    x_hat = (x - mean) / np.sqrt(var + eps)

    y = gamma * x_hat + beta

    cache = {
        "x": x,
        "mean": mean,
        "var": var,
        "x_hat": x_hat,
        "gamma": gamma
    }
    return y, cache

# Step 144 - lm_head_linear_forward
def lm_head_linear_forward(x, w_lm, b_lm):
    """Project hidden states (B,T,d_model) to logits (B,T,vocab_size)."""
    # TODO: project final hidden states to vocab-size logits via the language model head.
    return  {
        "logits": x @ w_lm + b_lm,
        "cache": {"x": x, "w_lm": w_lm}
    }

# Step 145 - full_model_forward
def full_model_forward(x_ids, model_params):
    """Run embeddings, all blocks, final LN, and LM head; return logits and caches."""
    # TODO: chain token+positional embeddings, Transformer blocks, final LayerNorm, and LM head.
    B, T = x_ids.shape
    out, cache = token_embedding_forward(x_ids, model_params["tok_emb"])
    pos_matrix = slice_positional_embedding(model_params["pos_emb"], T)
    token_emb = add_token_and_positional_embeddings(out, pos_matrix)
    x, caches = forward_through_all_blocks(token_emb, model_params["blocks"])
    y, ln_cache = final_layernorm_forward(x, model_params["ln_f"]["gamma"], model_params["ln_f"]["beta"])
    res = lm_head_linear_forward(y, model_params["lm_head"]["w_lm"], model_params["lm_head"]["b_lm"])
    caches = {
        "emb": {
        "tok_cache": {"token_ids": cache["token_ids"]},
        "seq_len": x_ids.shape[1]
        },
        "blocks": model_params["blocks"],
        "ln_f": ln_cache,
        "lm_head": res["cache"]
    }
    return res["logits"],  caches

# Step 146 - full_model_backward
def full_model_backward(d_logits, caches, model_params):
    """Propagate d_logits back through LM head, final LN, blocks, and embeddings.

    Args:
        d_logits: (B, T, V) gradient w.r.t. the model output
        caches: nested dict from full_model_forward with keys
                'emb', 'blocks', 'ln_f', 'lm_head'
        model_params: nested dict matching the forward's parameter tree

    Returns:
        grads: nested dict mirroring model_params with keys
               'tok_emb', 'pos_emb', 'blocks', 'ln_f': {'gamma', 'beta'},
               'lm_head': {'w_lm', 'b_lm'}
    """
    # TODO: walk the forward chain in reverse, returning a grads tree shaped like model_params
    z = caches["lm_head"]["x"]
    w_lm = caches["lm_head"]["w_lm"]
    dw_lm = np.sum(z.swapaxes(-1, -2) @ d_logits, axis=0)
    db_lm = np.sum(d_logits, axis=(0, 1))
    d_z = d_logits @ w_lm.T
    x_hat = caches["ln_f"]["x_hat"]
    var = caches["ln_f"]["var"]
    gamma = caches["ln_f"]["gamma"]
    d_gamma = np.sum(d_z * x_hat , axis=(0, 1))
    d_beta = np.sum(d_z, axis=(0, 1))
    g = d_z * gamma
    g = d_z * gamma
    eps = caches["ln_f"].get("eps", 1e-5)
    d_h = (
        g
        - g.mean(axis=-1, keepdims=True)
        - x_hat * (g * x_hat).mean(axis=-1, keepdims=True)
    ) / np.sqrt(var + eps)
    d_emb, block_grads = backward_through_all_blocks(
    d_h,
    caches["blocks"],
    model_params["blocks"]
    )
    token_ids = caches["emb"]["tok_cache"]["token_ids"]
    d_tok_emb = np.zeros_like(model_params["tok_emb"])

    np.add.at(d_tok_emb, token_ids, d_emb)

    seq_len = caches["emb"]["seq_len"]

    d_pos_emb = np.zeros_like(model_params["pos_emb"])

    d_pos_emb[:seq_len] = d_emb.sum(axis=0)
    grads = {
        "tok_emb": d_tok_emb,
        "pos_emb": d_pos_emb,

        "blocks": block_grads,

        "ln_f": {
            "gamma": d_gamma,
            "beta": d_beta
        },

        "lm_head": {
            "w_lm": dw_lm,
            "b_lm": db_lm
        }
    }
    return grads

# Step 147 - initialize_adam_moments
import numpy as np

def initialize_adam_moments(model_params):
    """Allocate zeroed Adam first- and second-moment buffers matching model_params."""
    # TODO: walk the nested parameter dict and build parallel (m, v) zero buffers
    def zeros_tree(params):
        if isinstance(params, dict):
            result = {}
            for key, value in params.items():
                result[key] = zeros_tree(value)
            return result 
        elif isinstance(params, list):
            result = []
            for value in params:
                result.append(zeros_tree(value))
            return result
        else:
            return np.zeros_like(params)
    m = zeros_tree(model_params)
    v = zeros_tree(model_params)
    return m, v

# Step 148 - initialize_adam_step_counter
def initialize_adam_step_counter():
    """Return the initial Adam step counter t."""
    # TODO: return the starting value of the Adam time-step counter.
    return 0

# Step 149 - adam_increment_step
def adam_increment_step(t):
    """Return t + 1 so Adam bias correction sees a positive step."""
    # TODO: return the next Adam step counter value
    return t + 1

# Step 150 - adam_update_first_moment
import numpy as np

def adam_update_first_moment(m, grad, beta1):
    """Return the updated Adam first-moment estimate."""
    # TODO: blend previous moment m with current grad using decay beta1
    m_t = m * beta1 + (1-beta1) * grad
    return m_t

# Step 151 - adam_update_second_moment
def adam_update_second_moment(v_prev, grad, beta2):
    """Update Adam's second-moment estimate v using squared gradient EMA."""
    # TODO: blend v_prev with the squared gradient using beta2
    v = v_prev * beta2 + (1-beta2) * grad * grad
    return v

# Step 152 - adam_bias_correction
def adam_bias_correction(m, v, beta1, beta2, t):
    """Return bias-corrected (m_hat, v_hat) for Adam at step t."""
    # TODO: divide m and v by (1 - beta**t) factors to remove init bias
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    return m_hat, v_hat

# Step 153 - adam_parameter_update
import numpy as np

def adam_parameter_update(param, m_hat, v_hat, lr, eps):
    """Apply the Adam update: param - lr * m_hat / (sqrt(v_hat) + eps)."""
    # TODO: return the updated parameter array of the same shape as param.
    param = param - lr * m_hat / (np.sqrt(v_hat) + eps)
    return param

# Step 154 - wire_full_training_loop
import numpy as np

def wire_full_training_loop(params, train_ids, val_ids,
                            block_size, batch_size, n_steps,
                            lr, betas, eps):

    beta1, beta2 = betas
    rng = np.random.default_rng(42)

    # 1. Initialize Adam moments
    def zeros_tree(p):
        if isinstance(p, dict):
            return {k: zeros_tree(value) for k, value in p.items()}

        elif isinstance(p, list):
            return [zeros_tree(value) for value in p]

        elif isinstance(p, np.ndarray):
            return np.zeros_like(p)

        return None

    m = zeros_tree(params)
    v = zeros_tree(params)
    t = 0
    history = []

    # 2. Adam update for nested parameters
    def adam_update_tree(p, g, m, v, t):

        if isinstance(p, dict):
            for k in g:
                p[k], m[k], v[k] = adam_update_tree(
                    p[k], g[k], m[k], v[k], t
                )

        elif isinstance(p, list):
            for i in range(len(p)):
                p[i], m[i], v[i] = adam_update_tree(
                    p[i], g[i], m[i], v[i], t
                )

        elif isinstance(p, np.ndarray):

            m = adam_update_first_moment(m, g, beta1)

            v = adam_update_second_moment(v, g, beta2)

            m_hat, v_hat = adam_bias_correction(
                m, v, beta1, beta2, t
            )

            p = adam_parameter_update(
                p, m_hat, v_hat, lr, eps
            )

        return p, m, v

    # 3. Training loop
    for step in range(n_steps):

        # Sample mini-batch
        X, Y = get_batch(
            train_ids, block_size, batch_size, rng
        )

        # Forward
        logits, caches = full_model_forward(X, params)

        # Cross-Entropy Loss
        B, T, V = logits.shape

        z = logits.reshape(-1, V)
        targets = Y.reshape(-1)

        z = z - np.max(z, axis=-1, keepdims=True)

        exp_z = np.exp(z)
        sum_exp = exp_z.sum(axis=-1, keepdims=True)

        probs = exp_z / sum_exp

        rows = np.arange(B * T)

        loss = np.mean(
            np.log(sum_exp[:, 0]) - z[rows, targets]
        )

        # Cross-Entropy gradient
        d_logits = probs.copy()
        d_logits[rows, targets] -= 1
        d_logits /= B * T

        d_logits = d_logits.reshape(B, T, V)

        # Backward
        grads = full_model_backward(
            d_logits, caches, params
        )

        # Adam update
        t += 1

        params, m, v = adam_update_tree(
            params, grads, m, v, t
        )

        # Record training loss
        history.append({
            "step": step,
            "train_loss": float(loss)
        })

    return params, history

# Step 155 - logging_and_validation_loss
def logging_and_validation_loss(params, val_ids, block_size, batch_size, n_eval_batches):
    """Estimate validation cross-entropy loss by averaging over several batches."""
    # TODO: sample n_eval_batches from val_ids and average the per-batch cross-entropy loss
    rng = np.random.default_rng(42)
    losses = []
    for i in range(n_eval_batches):
        x, y = get_batch(val_ids, block_size, batch_size, rng)
        logits, _ = full_model_forward(x, params)
        B, T, V = logits.shape
        z = logits.reshape(-1, V)
        targets = y.reshape(-1)
        z = z - np.max(z, axis = -1, keepdims=True)
        exp_z = np.exp(z)
        sum_exp = exp_z.sum(axis=-1, keepdims=True)
        rows = np.arange(B * T)
        loss = np.mean(
            np.log(sum_exp[:, 0]) - z[rows, targets]
        )
        losses.append(loss)
    return float(np.mean(losses))

# Step 156 - encode_prompt
import numpy as np

def encode_prompt(prompt, stoi):
    """Encode a string prompt to an int ndarray of shape (1, T)."""
    # TODO: convert prompt characters to ids via stoi and reshape to (1, T)
    out=  [encode_string(prompt, stoi)]
    out = np.array(out)
    return out

# Step 157 - crop_context_to_block_size
def crop_context_to_block_size(context_ids, block_size):
    # TODO: keep only the most recent block_size tokens of a (1, T) context
    _, T = context_ids.shape
    if T <= block_size:
        return context_ids
    return context_ids[:, T-block_size:]

# Step 158 - forward_to_get_logits
def forward_to_get_logits(params, context_ids):
    """Run the full model forward and return only the logits tensor."""
    # TODO: drive the full Tiny GPT forward pipeline and return logits of shape (1, T, V).
    logits, _ =  full_model_forward(context_ids, params)
    return logits

# Step 159 - take_last_position_logits
def take_last_position_logits(logits):
    """Return logits at the final time step with shape (1, vocab_size)."""
    # TODO: slice out the logits at the final time step from a (1, T, V) tensor.
    return logits[:, -1, :]

# Step 160 - apply_temperature
def apply_temperature(logits, temperature):
    """Scale logits by 1/temperature before softmax sampling."""
    # TODO: rescale logits by the temperature to sharpen or flatten sampling
    return logits / temperature

# Step 161 - top_k_filter
def top_k_filter(logits, k):
    """Return logits with all but the top-k entries per row set to -inf."""
    # TODO: keep only the top-k logits per row, replace the rest with -inf.
    _, T = logits.shape
    if k > T:
        return logits  
    logits_sort = np.sort(logits, axis=1)[:, ::-1]
    logits = np.where( logits <= logits_sort[:, k], float("-inf"), logits)
    return logits

# Step 162 - softmax_to_probs
def softmax_to_probs(logits):
    """Convert (1, V) logits into a row-wise probability distribution."""
    # TODO: apply numerically stable row-wise softmax to the input logits
    return stable_softmax_2d_rowwise(logits)

# Step 163 - sample_one_token
def sample_one_token(probs, rng):
    """Sample one token id from probs of shape (1, vocab_size) using rng."""
    # TODO: draw a single next-token id from the categorical distribution probs[0]
    _, V = probs.shape
    probs = probs.reshape(-1)
    return rng.choice((len(probs)), p=probs)

# Step 164 - append_token_to_sequence
import numpy as np

def append_token_to_sequence(context_ids, token_id):
    """Append token_id as a new final column to context_ids of shape (1, T)."""
    # TODO: return a (1, T+1) int array with token_id appended on the time axis
    return np.append(context_ids, [[token_id]], axis=-1)

# Step 165 - generation_loop_for_n_steps
def generation_loop_for_n_steps(params, prompt_ids, n_new_tokens, block_size, temperature, top_k, rng):
    """Iteratively generate n_new_tokens by repeatedly forwarding the cropped context."""
    # TODO: loop n_new_tokens times: crop, forward, last-step, temperature, top-k, softmax, sample, append
    for token in range(n_new_tokens):
        crop = crop_context_to_block_size(prompt_ids, block_size)
        logits = forward_to_get_logits(params, prompt_ids)
        logits = take_last_position_logits(logits)
        logits = apply_temperature(logits, temperature)
        logits = top_k_filter(logits, top_k)
        probs = softmax_to_probs(logits)
        one_token = sample_one_token(probs, rng)
        prompt_ids = append_token_to_sequence(prompt_ids, one_token)
    return prompt_ids

# Step 166 - decode_final_sequence
def decode_final_sequence(generated_ids, itos):
    """Decode a (1, T) id tensor into a string using itos."""
    # TODO: take the single row of generated_ids and decode it into a string.
    generated_ids = generated_ids.reshape(-1)
    return decode_ids(generated_ids, itos)

