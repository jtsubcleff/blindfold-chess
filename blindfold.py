#!/usr/bin/env python3
"""
Voice-only blindfold chess against Stockfish, or the human-like Maia engine
(--maia 1500, needs `brew install lc0` plus weights in ~/maia-weights). No board, no UI.

You speak moves; the engine's replies are read aloud with macOS `say`.
Speech recognition runs offline with Vosk, restricted each turn to the
phrases for the currently legal moves, so it can only hear legal moves.

Saying moves (files as plain letters or the NATO alphabet, mixed freely):
    e four / echo four              pawn move
    knight f three                  piece move
    knight b d two                  disambiguated (as in SAN)
    bishop takes c six              "takes" is optional
    e takes d five                  pawn capture
    g one f three                   from-square + to-square always works
    castle king side / castle short
    e eight queen                   promotion ("promote to queen" also works)

b, c, d, e and g sound alike, so when a sound-alike letter would make a
different legal move, you're asked to confirm. Use NATO words for those files
(delta, echo...) to skip the question, or pass --trust-letters.

Commands: repeat, status, position, history, take back, resign, help, quit

With --time MINUTES [--increment SECONDS], you play on a clock (the engine is
untimed). It runs only while the game waits for your move, prints after every
move, warns once out loud when you drop under a minute, and you lose on time.

The terminal shows moves in SAN (Nf3, exd5) while speech uses words. --silent
turns speech off entirely, leaving only the terminal.

With --type, you type moves in SAN instead (e4, Nf3, exd5, O-O, e8=Q) and the
same commands as words; the engine's moves are still spoken. Vosk isn't used.
"""

import argparse
import datetime
import json
import os
import queue
import random
import select
import shutil
import subprocess
import sys
import time

import chess
import chess.engine
import chess.pgn

FILES = dict(zip("abcdefgh", ["alpha", "bravo", "charlie", "delta",
                              "echo", "foxtrot", "golf", "hotel"]))
RANKS = dict(zip("12345678", ["one", "two", "three", "four",
                              "five", "six", "seven", "eight"]))
NATO_TO_LETTER = {v: k for k, v in FILES.items()}
# Letters that speech recognition easily confuses with each other.
E_SET = {"b", "c", "d", "e", "g"}
PIECE_LETTERS = {"K": "king", "Q": "queen", "R": "rook", "B": "bishop", "N": "knight"}
PIECE_TYPES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
               chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}

COMMANDS = {
    "repeat": "repeat", "say again": "repeat",
    "status": "status",
    "position": "position", "read position": "position",
    "history": "history",
    "take back": "takeback",
    "resign": "resign",
    "help": "help",
    "quit": "quit",
}

HELP = ("Say moves like e four, knight f three, or g one f three. Files can also be "
        "said as alpha, bravo, charlie and so on. "
        "Commands: repeat, status, position, history, take back, resign, quit.")

TYPED_HELP = ("Type moves in algebraic notation, like e4, N f3, e x d5, or O-O. "
              "Commands: repeat, status, position, history, take back, resign, quit.")
TYPED_HELP_SHOWN = ("Type moves in algebraic notation, like e4, Nf3, exd5, or O-O. "
                    "Commands: repeat, status, position, history, take back, resign, quit.")

# Every word the grammar can use, for the vocabulary check at startup.
VOCAB = (set(FILES) | set(FILES.values()) | set(RANKS.values()) | set(PIECE_TYPES.values())
         | {"takes", "castle", "castles", "side", "short", "long", "promote",
            "promotes", "to", "equals", "check", "checkmate", "mate", "yes", "no"}
         | {w for c in COMMANDS for w in c.split()})


# ---------- move <-> words ----------

def sq_words(square):
    name = chess.square_name(square)
    return f"{FILES[name[0]]} {RANKS[name[1]]}"


def san_words(san, promo="promotes to"):
    """Turn SAN like 'Nbxd2+' into 'knight bravo takes delta two check'."""
    core = san.rstrip("+#")
    suffix = " checkmate" if san.endswith("#") else " check" if san.endswith("+") else ""
    if core == "O-O":
        return "castles king side" + suffix
    if core == "O-O-O":
        return "castles queen side" + suffix
    out = []
    for ch in core:
        if ch in PIECE_LETTERS:
            out.append(PIECE_LETTERS[ch])
        elif ch in FILES:
            out.append(FILES[ch])
        elif ch in RANKS:
            out.append(RANKS[ch])
        elif ch == "x":
            out.append("takes")
        elif ch == "=":
            out.append(promo)
    return " ".join(out) + suffix


def move_phrases(board, move):
    """All the ways a player might say this move."""
    san = board.san(move)
    if board.is_castling(move):
        side = "king" if board.is_kingside_castling(move) else "queen"
        length = "short" if side == "king" else "long"
        forms = {f"castle {side} side", f"castles {side} side", f"{side} side castle",
                 f"castle {length}", f"castles {length}", f"{length} castle"}
    else:
        piece = board.piece_type_at(move.from_square)
        base = san_words(san.rstrip("+#").split("=")[0])
        bases = {base, base.replace(" takes", "")}
        if piece == chess.PAWN:
            bases |= {"pawn " + b for b in list(bases)}
        coord = f"{sq_words(move.from_square)} {sq_words(move.to_square)}"
        bases.add(coord)
        if board.is_capture(move):
            bases.add(f"{sq_words(move.from_square)} takes {sq_words(move.to_square)}")
        if piece != chess.PAWN:
            bases.add(f"{PIECE_TYPES[piece]} {coord}")
        if move.promotion:
            p = PIECE_TYPES[move.promotion]
            forms = {f"{b}{link}{p}" for b in bases
                     for link in (" ", " promote to ", " promotes to ", " equals ")}
        else:
            forms = bases
    if san[-1] in "+#":
        extras = ["check"] + (["checkmate", "mate"] if san.endswith("#") else [])
        forms |= {f"{f} {e}" for f in list(forms) for e in extras}
    return {v for f in forms for v in letter_variants(f)}


def letter_variants(phrase):
    """Every mix of NATO words and plain letters for the files in a phrase."""
    variants = [[]]
    for word in phrase.split():
        options = [word, NATO_TO_LETTER[word]] if word in NATO_TO_LETTER else [word]
        variants = [v + [o] for v in variants for o in options]
    return {" ".join(v) for v in variants}


def confusable(text, grammar):
    """True if swapping a sound-alike letter (b c d e g) gives a different legal move."""
    words = text.split()
    for i, word in enumerate(words):
        if word in E_SET:
            for alt in E_SET - {word}:
                other = grammar.get(" ".join(words[:i] + [alt] + words[i + 1:]))
                if other is not None and other != grammar[text]:
                    return True
    return False


def build_grammar(board):
    """Map each spoken phrase to exactly one legal move; drop ambiguous phrases."""
    table = {}
    for move in board.legal_moves:
        for phrase in move_phrases(board, move):
            table.setdefault(phrase, set()).add(move)
    return {p: next(iter(ms)) for p, ms in table.items() if len(ms) == 1}


# ---------- speaking the game state ----------

def numbered_history(board):
    """[(move number, color, SAN), ...] replayed from the game's starting position,
    which may be a custom FEN for a resumed game."""
    tmp, out = board.root(), []
    for m in board.move_stack:
        out.append((tmp.fullmove_number, tmp.turn, tmp.san(m)))
        tmp.push(m)
    return out


def san_history(board):
    return [san for _, _, san in numbered_history(board)]


def history_text(board, plies=8, spoken=True):
    """Recent moves: as words for speech, or as SAN movetext ("3. Bb5 a6 4. Ba4") to print."""
    recent = numbered_history(board)[-plies:]
    if not recent:
        return "No moves yet."
    if spoken:
        return ". ".join(f"{num} {'white' if turn == chess.WHITE else 'black'}, {san_words(san)}"
                         for num, turn, san in recent) + "."
    out = []
    for i, (num, turn, san) in enumerate(recent):
        if turn == chess.WHITE:
            out.append(f"{num}. {san}")
        else:
            out.append(f"{num}... {san}" if i == 0 else san)
    return " ".join(out)


def load_pgn(path):
    """Read the first game in a PGN file. Returns (board with its moves, the color
    labelled "You" in the headers or None)."""
    import logging
    logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)  # errors are reported below
    try:
        with open(os.path.expanduser(path)) as f:
            game = chess.pgn.read_game(f)
    except OSError as e:
        sys.exit(f"Couldn't open {path}: {e.strerror}")
    if game is None:
        sys.exit(f"No game found in {path}")
    if game.errors:
        sys.exit(f"Couldn't read {path}: {game.errors[0]}")
    board = game.end().board()
    result = game.headers.get("Result", "*")
    if board.is_game_over():
        sys.exit(f"That game is already over ({board.result()}).")
    if result != "*":
        sys.exit(f"That game already ended with result {result}.")
    you = next((c for c in ("White", "Black") if game.headers.get(c) == "You"), None)
    return board, you and you.lower()


def position_text(board, spoken=True):
    sq_text = sq_words if spoken else chess.square_name
    parts = []
    for color, cname in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        items = []
        for pt in (chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
            sqs = sorted(board.pieces(pt, color))
            if sqs:
                name = PIECE_TYPES[pt] + ("s" if len(sqs) > 1 else "")
                items.append(f"{name} " + ", ".join(sq_text(s) for s in sqs))
        parts.append(f"{cname}: " + "; ".join(items))
    return ". ".join(parts) + "."


def status_text(board, user_color, spoken=True):
    you = "white" if user_color == chess.WHITE else "black"
    turn = "your move" if board.turn == user_color else "engine to move"
    text = f"Move {board.fullmove_number}. You are {you}, {turn}."
    if board.move_stack:
        last = san_history(board)[-1]
        text += f" Last move: {san_words(last) if spoken else last}."
    if board.is_check():
        text += " You are in check." if board.turn == user_color else " Engine is in check."
    return text


# ---------- audio ----------

class Voice:
    def __init__(self, voice=None, rate=None, print_text=True, silent=False):
        self.cmd = ["say"] + (["-v", voice] if voice else []) + (["-r", str(rate)] if rate else [])
        self.print_text = print_text
        self.silent = silent

    def say(self, text, shown=None):
        """Speak `text`; print `shown` instead when given (moves print as SAN)."""
        if self.print_text:
            print(f"  > {shown or text}")
        if not self.silent:
            subprocess.run(self.cmd + [text])

    def say_board(self, make_text):
        """Speak make_text(spoken=True) and print make_text(spoken=False)."""
        self.say(make_text(spoken=True), make_text(spoken=False))


FLAG = [("__flag__", 0.0)]  # listen() result when the player's clock runs out


class Clock:
    """The player's clock (the engine isn't timed). It only runs while the game is
    waiting for the player's move, so time spent on speech output is not charged."""

    def __init__(self, minutes, increment, voice):
        self.remaining = minutes * 60
        self.increment = increment
        self.voice = voice
        self.since = None
        self.warned = self.remaining <= 60  # announce only on first dropping under a minute

    def start(self):
        self.since = time.monotonic()

    def stop(self):
        if self.since is not None:
            self.remaining -= time.monotonic() - self.since
            self.since = None

    def left(self):
        return self.remaining - (time.monotonic() - self.since if self.since is not None else 0)

    def add_increment(self):
        self.remaining += self.increment

    def tick(self):
        """Called while waiting for input. Returns "flag" when time is up, "spoke"
        after announcing the one-minute warning, else None."""
        left = self.left()
        if left <= 0:
            return "flag"
        if not self.warned and left < 60:
            self.warned = True
            self.stop()
            self.voice.say("Under one minute remaining.")
            self.start()
            return "spoke"
        return None

    def __str__(self):
        secs = max(0.0, self.left())
        if secs < 10:
            return f"{secs:.1f}s"
        secs = int(secs)
        return f"{secs // 60}:{secs % 60:02d}"


class Listener:
    def __init__(self, model_path, device=None):
        import sounddevice as sd
        from vosk import KaldiRecognizer, Model, SetLogLevel
        SetLogLevel(-1)
        self.sd, self.KaldiRecognizer = sd, KaldiRecognizer
        self.model = Model(model_path)
        self.device = device
        self.rate = int(sd.query_devices(device, "input")["default_samplerate"])

    def listen(self, phrases, clock=None):
        """Block until something is heard. Returns the recognizer's best guesses as
        [(text, score), ...], best first, or FLAG if `clock` runs out first."""
        rec = self.KaldiRecognizer(self.model, self.rate, json.dumps(sorted(phrases) + ["[unk]"]))
        rec.SetMaxAlternatives(5)
        q = queue.Queue()

        def callback(indata, frames, t, status):
            q.put(bytes(indata))

        with self.sd.RawInputStream(samplerate=self.rate, blocksize=self.rate // 4,
                                    device=self.device, dtype="int16", channels=1,
                                    callback=callback):
            while True:
                status = clock.tick() if clock else None
                if status == "flag":
                    return FLAG
                if status == "spoke":
                    # Throw away audio of our own announcement so it isn't recognized.
                    rec.Reset()
                    while not q.empty():
                        q.get_nowait()
                try:
                    data = q.get(timeout=0.25)
                except queue.Empty:
                    continue
                if rec.AcceptWaveform(data):
                    alts = [(a["text"].strip(), a["confidence"])
                            for a in json.loads(rec.Result()).get("alternatives", [])]
                    if alts and alts[0][0]:
                        return alts


def pick_move(alts, grammar, margin):
    """Choose the best guess that is a legal move phrase. Returns (phrase, unsure);
    unsure means the top guess wasn't a move, or a different legal move scored
    within `margin` of the chosen one."""
    valid = [(t, s) for t, s in alts if t in grammar]
    if not valid:
        return None, False
    text, score = valid[0]
    unsure = text != alts[0][0] or any(
        grammar[t] != grammar[text] and score - s < margin for t, s in valid[1:])
    return text, unsure


def check_vocab(model_path):
    for root, _, files in os.walk(model_path):
        if "words.txt" in files:
            with open(os.path.join(root, "words.txt")) as f:
                vocab = {line.split()[0] for line in f if line.strip()}
            missing = VOCAB - vocab
            if missing:
                print("Warning: these words aren't in the model's vocabulary and will be "
                      "ignored:", ", ".join(sorted(missing)))
            return


class Typist:
    """Keyboard stand-in for Listener (--type): reads one line per call."""

    def listen(self, phrases=None, clock=None):
        if clock is None:
            try:
                text = input("> ")
            except EOFError:  # Ctrl-D ends the game like Ctrl-C
                raise KeyboardInterrupt
            return [(text.strip(), 0.0)]
        # With a clock, poll the keyboard so the clock can flag and warn mid-thought.
        print("> ", end="", flush=True)
        while True:
            status = clock.tick()
            if status == "flag":
                print()
                return FLAG
            if status == "spoke":
                print("> ", end="", flush=True)
            ready, _, _ = select.select([sys.stdin], [], [], 0.25)
            if ready:
                line = sys.stdin.readline()
                if not line:  # Ctrl-D
                    raise KeyboardInterrupt
                return [(line.strip(), 0.0)]


def parse_typed_move(board, text):
    """Returns (move, error message). Accepts SAN such as e4, Nbd2, exd5, O-O, e8=Q."""
    try:
        return board.parse_san(text), None
    except chess.AmbiguousMoveError:
        return None, ("Ambiguous move. Add the piece's file or rank, like N b d 2.",
                      "Ambiguous move. Add the piece's file or rank, like Nbd2.")
    except chess.IllegalMoveError:
        return None, ("Illegal move.", None)
    except ValueError:
        return None, ("Not a move. Type it in algebraic notation, like e4 or N f3.",
                      "Not a move. Type it in algebraic notation, like e4 or Nf3.")


def ask_yes_no(listener, voice, question, shown=None):
    voice.say(question, shown)
    while True:
        text = listener.listen(["yes", "no"])[0][0].lower()
        if text in ("yes", "no", "y", "n"):
            return text.startswith("y")
        voice.say("Yes or no?")


# ---------- game ----------

def find_stockfish(path):
    for candidate in (path, shutil.which("stockfish"), "/opt/homebrew/bin/stockfish",
                      "/usr/local/bin/stockfish"):
        if candidate and os.path.exists(candidate):
            return candidate
    sys.exit("Stockfish not found. Install it with: brew install stockfish")


MAIA_LEVELS = range(1100, 2000, 100)

# Maia plays the same move every time in a given position, so (like the Maia
# bots on Lichess) the engine picks its opening moves from a weighted book and
# hands over to the engine once the game leaves it. Weights are rough popularity.
OPENING_LINES = [
    (8, "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7"),           # Ruy Lopez
    (8, "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6"),             # Italian
    (4, "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 Be7 O-O O-O"),           # Two Knights, quiet
    (4, "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6"),       # Scotch
    (3, "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5"),           # Petroff
    (2, "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4 Nf3 Be7"),          # Vienna
    (1, "e4 e5 f4 exf4 Nf3 g5 h4 g4 Ne5 Nf6"),             # King's Gambit
    (6, "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6"),           # Najdorf
    (4, "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6 Nc3 Bg7"),          # Accelerated Dragon
    (3, "e4 c5 Nf3 e6 d4 cxd4 Nxd4 Nc6 Nc3 Qc7"),          # Taimanov
    (2, "e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7 d3 d6"),              # Closed Sicilian
    (3, "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4 Nf3 Nc6"),            # Alapin
    (3, "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7"),            # French, classical
    (3, "e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6"),               # French, advance
    (2, "e4 e6 d4 d5 exd5 exd5 Nf3 Nf6 Bd3 Bd6"),          # French, exchange
    (3, "e4 c6 d4 d5 e5 Bf5 Nf3 e6 Be2 Nd7"),              # Caro-Kann, advance
    (3, "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6"),          # Caro-Kann, classical
    (3, "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6 Nf3 Bf5"),         # Scandinavian
    (2, "e4 d6 d4 Nf6 Nc3 g6 Be3 Bg7 Qd2 c6"),             # Pirc
    (1, "e4 g6 d4 Bg7 Nc3 d6 Be3 a6 Qd2 Nd7"),             # Modern
    (5, "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O"),             # Queen's Gambit Declined
    (4, "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5"),            # Slav
    (2, "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6 Bxc4 c5"),            # Queen's Gambit Accepted
    (5, "d4 d5 Bf4 Nf6 e3 e6 Nf3 c5 c3 Nc6"),              # London
    (4, "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O"),             # King's Indian
    (4, "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5"),             # Nimzo-Indian
    (2, "d4 Nf6 c4 e6 Nf3 b6 g3 Ba6 b3 Bb4+"),             # Queen's Indian
    (1, "d4 Nf6 c4 c5 d5 b5 cxb5 a6 bxa6 Bxa6"),           # Benko Gambit
    (3, "d4 Nf6 Bf4 g6 e3 Bg7 Nf3 O-O Be2 d6"),            # London vs. KID setup
    (1, "d4 f5 g3 Nf6 Bg2 g6 Nf3 Bg7 O-O O-O"),            # Dutch
    (3, "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5 cxd5 Nxd5"),          # English, reversed Sicilian
    (2, "c4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7 Nf3 e6"),             # English, symmetrical
    (2, "Nf3 d5 g3 Nf6 Bg2 c6 O-O Bg4 d3 Nbd7"),           # Reti
    (2, "Nf3 Nf6 c4 g6 Nc3 Bg7 e4 d6 d4 O-O"),             # Reti into King's Indian
]


def build_opening_book():
    """Map each position (by Zobrist hash, so transpositions match) to {move: weight}."""
    import chess.polyglot
    book = {}
    for weight, line in OPENING_LINES:
        board = chess.Board()
        for san in line.split():
            move = board.parse_san(san)
            moves = book.setdefault(chess.polyglot.zobrist_hash(board), {})
            moves[move] = moves.get(move, 0) + weight
            board.push(move)
    return book


def book_move(board, book, polyglot_path=None):
    """A weighted-random book move for this position, or None when out of book."""
    import chess.polyglot
    if polyglot_path:
        with chess.polyglot.open_reader(polyglot_path) as reader:
            try:
                return reader.weighted_choice(board).move
            except IndexError:
                pass
    moves = book.get(chess.polyglot.zobrist_hash(board))
    if moves:
        return random.choices(list(moves), weights=list(moves.values()))[0]
    return None


def find_lc0(path):
    for candidate in (path, shutil.which("lc0"), "/opt/homebrew/bin/lc0", "/usr/local/bin/lc0"):
        if candidate and os.path.exists(candidate):
            return candidate
    sys.exit("lc0 not found (needed for Maia). Install it with: brew install lc0")


def find_maia_weights(folder, level):
    path = os.path.join(os.path.expanduser(folder), f"maia-{level}.pb.gz")
    if not os.path.exists(path):
        sys.exit(f"Maia weights not found at {path}. Download maia-{level}.pb.gz from "
                 "https://github.com/CSSLab/maia-chess/releases into that folder.")
    return path


def configure_strength(engine, elo, skill):
    if skill is not None:
        engine.configure({"Skill Level": max(0, min(20, skill))})
        return f"skill level {skill}"
    opt = engine.options["UCI_Elo"]
    clamped = max(opt.min, min(opt.max, elo))
    if clamped != elo:
        print(f"Note: Stockfish's Elo range is {opt.min}-{opt.max}; using {clamped}. "
              f"For weaker play, use --skill 0 to 20 instead.")
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": clamped})
    return f"rated {clamped}"


def save_pgn(board, user_color, engine_name, result, time_control=None):
    game = chess.pgn.Game.from_board(board)
    if time_control:
        game.headers["TimeControl"] = time_control
    game.headers["Event"] = "Blindfold game"
    game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
    game.headers["White"] = "You" if user_color == chess.WHITE else engine_name
    game.headers["Black"] = engine_name if user_color == chess.WHITE else "You"
    game.headers["Result"] = result
    folder = os.path.expanduser("~/blindfold-chess-games")
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    path, n = stem + ".pgn", 1
    while os.path.exists(path):  # never overwrite an earlier save
        n += 1
        path = f"{stem}_{n}.pgn"
    with open(path, "w") as f:
        print(game, file=f)
    print(f"Game saved to {path}")


def main():
    ap = argparse.ArgumentParser(description="Voice-only blindfold chess against Stockfish.")
    ap.add_argument("--model", default=os.path.expanduser("~/vosk-model-small-en-us-0.15"),
                    help="path to the unzipped Vosk model")
    ap.add_argument("--color", choices=["white", "black", "random"],
                    help="your color (default: white, or your side in a --resume game)")
    ap.add_argument("--resume", metavar="PGN",
                    help="continue the game in this PGN file (e.g. one saved in ~/blindfold-chess-games)")
    ap.add_argument("--elo", type=int, default=1500, help="engine rating (Stockfish min is about 1320)")
    ap.add_argument("--skill", type=int, help="Stockfish skill level 0-20 instead of --elo (0 is weakest)")
    ap.add_argument("--think", type=float, default=0.5, help="engine seconds per move")
    ap.add_argument("--stockfish", help="path to the stockfish binary")
    ap.add_argument("--maia", type=int, choices=MAIA_LEVELS, metavar="{1100,1200,...,1900}",
                    help="play human-like Maia at this rating instead of Stockfish")
    ap.add_argument("--maia-weights", default="~/maia-weights",
                    help="folder holding maia-XXXX.pb.gz files")
    ap.add_argument("--lc0", help="path to the lc0 binary (used for Maia)")
    ap.add_argument("--book", help="optional Polyglot opening book (.bin), tried before the built-in one")
    ap.add_argument("--no-book", action="store_true",
                    help="engine plays its own opening moves (Maia will repeat the same openings)")
    ap.add_argument("--time", type=float, metavar="MINUTES",
                    help="play on a clock: your starting time in minutes (the engine isn't timed)")
    ap.add_argument("--increment", type=float, default=0, metavar="SECONDS",
                    help="seconds added to your clock after each of your moves (with --time)")
    ap.add_argument("--voice", help="macOS voice name, e.g. Samantha (see: say -v '?')")
    ap.add_argument("--rate", type=int, help="speech rate in words per minute")
    ap.add_argument("--confirm-margin", type=float, default=3.0,
                    help="ask 'did you say...' when a different legal move scored within this "
                         "of the best guess (bigger = ask more often, 0 = never)")
    ap.add_argument("--type", action="store_true",
                    help="type your moves in SAN (e4, Nf3, O-O) instead of speaking; "
                         "the engine's moves are still read aloud and Vosk isn't loaded")
    ap.add_argument("--confirm-all", action="store_true", help="confirm every move before playing it")
    ap.add_argument("--trust-letters", action="store_true",
                    help="don't confirm moves said with sound-alike letters (b c d e g)")
    ap.add_argument("--no-echo", action="store_true", help="don't read your move back before playing it")
    ap.add_argument("--no-text", action="store_true", help="don't print anything to the terminal")
    ap.add_argument("--silent", action="store_true",
                    help="don't speak anything (moves, warnings, messages); everything is printed instead")
    args = ap.parse_args()

    if args.type:
        listener = Typist()
    else:
        if not os.path.isdir(args.model):
            sys.exit(f"Vosk model not found at {args.model}. See setup instructions.")
        check_vocab(args.model)
        listener = Listener(args.model)

    board, pgn_color = load_pgn(args.resume) if args.resume else (chess.Board(), None)
    color = args.color or pgn_color or "white"
    if color == "random":
        color = random.choice(["white", "black"])
    user_color = chess.WHITE if color == "white" else chess.BLACK
    if args.silent and args.no_text:
        sys.exit("--silent and --no-text together would leave you with no output at all.")
    voice = Voice(args.voice, args.rate, print_text=not args.no_text, silent=args.silent)
    if args.time is not None and args.time <= 0:
        sys.exit("--time must be more than 0 minutes.")
    if args.increment and args.time is None:
        sys.exit("--increment needs --time.")
    clock = Clock(args.time, args.increment, voice) if args.time else None
    if args.maia:
        weights = find_maia_weights(args.maia_weights, args.maia)
        engine = chess.engine.SimpleEngine.popen_uci([find_lc0(args.lc0), f"--weights={weights}"],
                                                     stderr=subprocess.DEVNULL)  # hide lc0's startup chatter
        # One node = Maia's raw prediction of a human move. More search makes it
        # stronger and less human.
        limit = chess.engine.Limit(nodes=1)
    else:
        engine = chess.engine.SimpleEngine.popen_uci(find_stockfish(args.stockfish))
        limit = chess.engine.Limit(time=args.think)
    engine_name = "Engine"
    if args.book and not os.path.exists(args.book):
        sys.exit(f"Opening book not found at {args.book}")
    book = {} if args.no_book else build_opening_book()
    result = "*"
    engine_moves = [san for _, turn, san in numbered_history(board) if turn != user_color]
    last_engine = engine_moves[-1] if engine_moves else None  # SAN

    def log(msg):
        if not args.no_text:
            print(msg)

    try:
        if args.maia:
            engine_name = f"Maia {args.maia}"
            intro = f"Maia, rated {args.maia}"
        else:
            strength = configure_strength(engine, args.elo, args.skill)
            engine_name = f"Stockfish ({strength})"
            intro = f"Engine {strength}"
        if clock:
            mins = f"{args.time:g} minute" + ("" if args.time == 1 else "s")
            inc = f" plus {args.increment:g} second" + ("" if args.increment == 1 else "s") \
                if args.increment else ""
            intro += f". You have {mins}{inc} on your clock"
        how = "Type" if args.type else "Say"
        if args.resume:
            voice.say_board(lambda spoken: f"Resuming game. {intro}. "
                            f"{status_text(board, user_color, spoken)} {how} help for commands.")
        else:
            voice.say(f"New game. You are {color}. {intro}. {how} help for commands.")

        while not board.is_game_over():
            if board.turn != user_color:
                move = None if args.no_book else book_move(board, book, args.book)
                if move is None:
                    move = engine.play(board, limit).move
                last_engine = board.san(move)
                board.push(move)
                voice.say(san_words(last_engine), last_engine)
                if clock:
                    log(f"  your clock: {clock}")
                continue

            typed_move = typed_error = move_text = None
            unsure = False
            if clock:
                clock.start()
            grammar = None if args.type else build_grammar(board)
            alts = listener.listen(None if args.type else list(grammar) + list(COMMANDS), clock)
            if clock:
                clock.stop()
            if alts is FLAG:
                if board.has_insufficient_material(not user_color):
                    result = "1/2-1/2"
                    voice.say("Your time ran out, but the engine can't checkmate you. Draw.")
                else:
                    result = "0-1" if user_color == chess.WHITE else "1-0"
                    voice.say("Your time ran out. The engine wins on time.")
                break

            if args.type:
                text = alts[0][0]
                if not text:
                    continue
                cmd = COMMANDS.get(text.lower()) or ("takeback" if text.lower() == "takeback" else None)
                if not cmd:
                    typed_move, typed_error = parse_typed_move(board, text)
            else:
                text = alts[0][0]
                log(f"  heard: {text}" + "".join(
                    f"  | {t} ({s - alts[0][1]:+.1f})" for t, s in alts[1:] if t))
                cmd = COMMANDS.get(text)
                if not cmd:
                    move_text, unsure = pick_move(alts, grammar, args.confirm_margin)

            if cmd == "repeat":
                if last_engine:
                    voice.say(san_words(last_engine), last_engine)
                else:
                    voice.say("No engine moves yet.")
            elif cmd == "status":
                voice.say_board(lambda spoken: status_text(board, user_color, spoken))
            elif cmd == "position":
                voice.say_board(lambda spoken: position_text(board, spoken))
            elif cmd == "history":
                voice.say_board(lambda spoken: history_text(board, spoken=spoken))
            elif cmd == "help":
                if args.type:
                    voice.say(TYPED_HELP, TYPED_HELP_SHOWN)
                else:
                    voice.say(HELP)
            elif cmd == "takeback":
                if len(board.move_stack) >= 2:
                    board.pop()
                    board.pop()
                    hist = san_history(board)
                    last_engine = hist[-1] if hist else None
                    voice.say_board(lambda spoken: "Taken back. " + status_text(board, user_color, spoken))
                else:
                    voice.say("Nothing to take back.")
            elif cmd == "resign":
                if ask_yes_no(listener, voice, "Resign?"):
                    result = "0-1" if user_color == chess.WHITE else "1-0"
                    voice.say("You resigned.")
                    break
                voice.say("Game continues. Your move.")
            elif cmd == "quit":
                if ask_yes_no(listener, voice, "Quit this game?"):
                    voice.say("Goodbye.")
                    break
                voice.say("Your move.")
            elif move_text:
                move = grammar[move_text]
                san = board.san(move)
                spoken = san_words(san)
                unsure = unsure or (not args.trust_letters and confusable(move_text, grammar))
                if args.confirm_all or unsure:
                    if not ask_yes_no(listener, voice, f"Did you say {spoken}?", f"Did you say {san}?"):
                        voice.say("OK, say your move.")
                        continue
                elif not args.no_echo:
                    voice.say(spoken, san)
                board.push(move)
                if clock:
                    clock.add_increment()
                    log(f"  your clock: {clock}")
            elif typed_move:
                if not args.no_echo:
                    san = board.san(typed_move)
                    voice.say(san_words(san), san)
                board.push(typed_move)
                if clock:
                    clock.add_increment()
                    log(f"  your clock: {clock}")
            elif typed_error:
                voice.say(*typed_error)
            else:
                # Usually background noise while you think: stay quiet, keep listening.
                log("  (ignored: not a legal move or command)")

        outcome = board.outcome()
        if outcome:
            result = outcome.result()
            if outcome.winner is None:
                how = outcome.termination.name.replace("_", " ").lower()
                voice.say(f"Draw by {how}.")
            elif outcome.winner == user_color:
                voice.say("Checkmate. You win.")
            else:
                voice.say("Checkmate. The engine wins.")
    except KeyboardInterrupt:
        print()
    finally:
        engine.quit()
        if board.move_stack:
            save_pgn(board, user_color, engine_name, result,
                     f"{args.time * 60:g}+{args.increment:g}" if clock else None)


if __name__ == "__main__":
    main()
