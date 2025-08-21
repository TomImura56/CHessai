# filename: alphabeta_chess_ai_pretty.py
import chess
import random
import time
from typing import Optional, Tuple, List
from colorama import Fore, Style

# Piece values
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Unicode pieces for nicer board display
UNICODE_PIECES = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚",
}

def pretty_board(board: chess.Board) -> str:
    """Render a board with unicode pieces and ranks/files."""
    board_str = ""
    for rank in range(7, -1, -1):
        board_str += f"{rank+1} "
        for file in range(8):
            square = chess.square(file, rank)
            piece = board.piece_at(square)
            if piece:
                board_str += UNICODE_PIECES[piece.symbol()]
            else:
                # Light / dark squares
                board_str += "·" if (rank + file) % 2 == 0 else " "
            board_str += " "
        board_str += "\n"
    board_str += "  a b c d e f g h\n"
    return board_str


# ------------- AI Implementation (Minimax + Alpha-Beta) -------------
class AlphaBetaChessAI:
    def __init__(self, board: Optional[chess.Board] = None, max_depth: int = 3, think_time: Optional[float] = None):
        self.state: chess.Board = board if board else chess.Board()
        self.max_depth = max_depth
        self.think_time = think_time
        self._time_start = 0.0
        self._time_abort = False

    def choose_move(self) -> Optional[chess.Move]:
        if self.state.is_game_over():
            return None
        self._time_start = time.time()
        self._time_abort = False
        best_move = None
        best_score = -float("inf") if self.state.turn == chess.WHITE else float("inf")
        for depth in range(1, self.max_depth + 1):
            score, move = self._search_root(depth)
            if self._time_abort:
                break
            if move is not None:
                best_move, best_score = move, score
        return best_move

    def play_ai_move(self) -> Optional[chess.Move]:
        move = self.choose_move()
        if move:
            self.state.push(move)
        return move

    def _search_root(self, depth: int) -> Tuple[int, Optional[chess.Move]]:
        alpha, beta = -float("inf"), float("inf")
        best_move = None
        if self.state.turn == chess.WHITE:
            best_score = -float("inf")
            for move in self._ordered_moves(self.state):
                if self._time_exceeded():
                    return best_score, best_move
                self.state.push(move)
                score = self._minimax(depth - 1, alpha, beta, maximizing=False)
                self.state.pop()
                if score > best_score:
                    best_score, best_move = score, move
                alpha = max(alpha, best_score)
                if alpha >= beta:
                    break
        else:
            best_score = float("inf")
            for move in self._ordered_moves(self.state):
                if self._time_exceeded():
                    return best_score, best_move
                self.state.push(move)
                score = self._minimax(depth - 1, alpha, beta, maximizing=True)
                self.state.pop()
                if score < best_score:
                    best_score, best_move = score, move
                beta = min(beta, best_score)
                if alpha >= beta:
                    break
        return best_score, best_move

    def _minimax(self, depth: int, alpha: float, beta: float, maximizing: bool) -> int:
        if self._time_exceeded():
            return self._evaluate(self.state)
        if depth == 0 or self.state.is_game_over():
            return self._evaluate(self.state)
        if maximizing:
            value = -float("inf")
            for move in self._ordered_moves(self.state):
                self.state.push(move)
                value = max(value, self._minimax(depth - 1, alpha, beta, False))
                self.state.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return int(value)
        else:
            value = float("inf")
            for move in self._ordered_moves(self.state):
                self.state.push(move)
                value = min(value, self._minimax(depth - 1, alpha, beta, True))
                self.state.pop()
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return int(value)

    def _ordered_moves(self, board: chess.Board) -> List[chess.Move]:
        def mvv_lva(move: chess.Move) -> int:
            score = 0
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)
                v = PIECE_VALUES.get(victim.piece_type, 0) if victim else 0
                a = PIECE_VALUES.get(attacker.piece_type, 0) if attacker else 0
                score += (v - a) + 1000
            if move.promotion:
                score += 800 + PIECE_VALUES.get(move.promotion, 0)
            return score
        moves = list(board.legal_moves)
        moves.sort(key=mvv_lva, reverse=True)
        return moves

    def _evaluate(self, board: chess.Board) -> int:
        if board.is_game_over():
            if board.is_checkmate():
                return 10000 if not board.turn else -10000
            return 0
        score = 0
        for piece_type, value in PIECE_VALUES.items():
            score += len(board.pieces(piece_type, chess.WHITE)) * value
            score -= len(board.pieces(piece_type, chess.BLACK)) * value
        return int(score)

    def _time_exceeded(self) -> bool:
        if self.think_time is None:
            return False
        if (time.time() - self._time_start) >= self.think_time:
            self._time_abort = True
            return True
        return False


def play_console(ai: AlphaBetaChessAI):
    print(Fore.YELLOW + "Welcome to Chess AI! You are White. Enter moves in UCI (e.g., e2e4)." + Style.RESET_ALL)
    print(pretty_board(ai.state))
    while not ai.state.is_game_over():
        if ai.state.turn == chess.WHITE:
            user = input(Fore.CYAN + "Your move (or 'quit'): " + Style.RESET_ALL).strip()
            if user.lower() in ("quit", "exit"):
                break
            try:
                move = chess.Move.from_uci(user)
            except ValueError:
                print(Fore.RED + "Invalid move format. Use UCI like e2e4." + Style.RESET_ALL)
                continue
            if move not in ai.state.legal_moves:
                print(Fore.RED + "Illegal move." + Style.RESET_ALL)
                continue
            ai.state.push(move)
            print(pretty_board(ai.state))
        else:
            print(Fore.MAGENTA + "AI thinking..." + Style.RESET_ALL)
            move = ai.play_ai_move()
            print(Fore.GREEN + f"AI plays: {move}" + Style.RESET_ALL)
            print(pretty_board(ai.state))

    if ai.state.is_game_over():
        result = ai.state.result()
        if result == "1-0":
            print(Fore.CYAN + "White wins!" + Style.RESET_ALL)
        elif result == "0-1":
            print(Fore.GREEN + "Black (AI) wins!" + Style.RESET_ALL)
        else:
            print(Fore.YELLOW + "It's a draw." + Style.RESET_ALL)


if __name__ == "__main__":
    ai = AlphaBetaChessAI(max_depth=3)
    play_console(ai)
