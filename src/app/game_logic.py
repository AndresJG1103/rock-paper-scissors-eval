from typing import Dict, Any
from enum import Enum

from .logger import get_logger
from .settings import get_settings

logger = get_logger("game")
settings = get_settings()

class GameResult(Enum):
    """Possible game results"""
    PLAYER_A_WINS = "player_a"
    PLAYER_B_WINS = "player_b"
    TIE = "tie"
    INVALID = "invalid"

class GameLogic:
    """Main game logic for Rock-Paper-Scissors"""
    
    def __init__(self):
        # Game rules: {winner: loser}
        self.rules = {
            "rock": "scissors",
            "paper": "rock", 
            "scissors": "paper"
        }
        
        # Mensajes de victoria
        self.win_messages = {
            ("rock", "scissors"): "Piedra aplasta Tijera",
            ("paper", "rock"): "Papel envuelve Piedra",
            ("scissors", "paper"): "Tijera corta Papel"
        }
        
        self.min_confidence = settings.game.min_confidence
        self.tie_threshold = settings.game.tie_threshold
    
    def determine_winner(self, pred_a: Dict[str, Any], pred_b: Dict[str, Any]) -> Dict[str, Any]:
        """Determine the winner of the game based on predictions

        Args:
            pred_a (Dict[str, Any]): Prediction for player A
            pred_b (Dict[str, Any]): Prediction for player B

        Returns:
            Dict[str, Any]: Result of the game
        """
        try:
            # Get gestures and confidences
            gesture_a = pred_a.get("class", "unknown")
            gesture_b = pred_b.get("class", "unknown")
            conf_a = pred_a.get("confidence", 0.0)
            conf_b = pred_b.get("confidence", 0.0)
            
            # Log gestures and confidences
            logger.debug(f"Game: {gesture_a} ({conf_a:.3f}) vs {gesture_b} ({conf_b:.3f})")

            # Validate minimum confidences
            if conf_a < self.min_confidence or conf_b < self.min_confidence:
                return self._invalid_result("Insufficient confidence in predictions")

            # Validate gestures
            if gesture_a not in self.rules or gesture_b not in self.rules:
                return self._invalid_result("Unrecognized gesture")

            # Case: Tie
            if gesture_a == gesture_b:
                return self._tie_result(gesture_a, conf_a, conf_b)
            
            # Determine winner
            if self.rules[gesture_a] == gesture_b:
                # Player A wins
                reason = self.win_messages.get((gesture_a, gesture_b), f"{gesture_a} beats {gesture_b}")
                return self._winner_result(GameResult.PLAYER_A_WINS, reason, gesture_a, gesture_b, conf_a, conf_b)
            
            elif self.rules[gesture_b] == gesture_a:
                # Player B wins
                reason = self.win_messages.get((gesture_b, gesture_a), f"{gesture_b} beats {gesture_a}")
                return self._winner_result(GameResult.PLAYER_B_WINS, reason, gesture_a, gesture_b, conf_a, conf_b)
            
            else:
                return self._invalid_result("Invalid gesture combination")
        except Exception as e:
            logger.error(f"❌ Error determining winner: {e}")
            return self._invalid_result(f"Internal error: {str(e)}")

    def _winner_result(self, winner: GameResult, reason: str, gesture_a: str, gesture_b: str, conf_a: float, conf_b: float) -> Dict[str, Any]:
        """Create winner result"""
        result = {
            "winner": winner.value,
            "reason": reason,
            "status": "success",
            "game_valid": True,
            "gestures": {
                "player_a": gesture_a,
                "player_b": gesture_b
            },
            "confidences": {
                "player_a": conf_a,
                "player_b": conf_b
            }
        }
        
        logger.debug(f"Winner: {winner.value} - {reason}")
        return result
    
    def _tie_result(self, gesture: str, conf_a: float, conf_b: float) -> Dict[str, Any]:
        """Create tie result"""

        # Check if there is a significant confidence difference for tiebreaker
        conf_diff = abs(conf_a - conf_b)
        
        if conf_diff > self.tie_threshold:
            winner = "player_a" if conf_a > conf_b else "player_b"
            reason = f"Tie on gesture ({gesture}), wins by higher confidence"
            
            result = {
                "winner": winner,
                "reason": reason,
                "status": "success",
                "game_valid": True,
                "tie_broken_by": "confidence",
                "gestures": {
                    "player_a": gesture,
                    "player_b": gesture
                },
                "confidences": {
                    "player_a": conf_a,
                    "player_b": conf_b
                }
            }
            
            logger.debug(f"Tiebreaker applied: {winner} wins by confidence difference of {conf_diff:.3f}")
            
        else:
            result = {
                "winner": "tie",
                "reason": f"Perfect tie - both played {gesture}",
                "status": "success",
                "game_valid": True,
                "gestures": {
                    "player_a": gesture,
                    "player_b": gesture
                },
                "confidences": {
                    "player_a": conf_a,
                    "player_b": conf_b
                }
            }
            
            logger.info(f"Perfect tie: {gesture}")
        
        return result
    
    def _invalid_result(self, reason: str) -> Dict[str, Any]:
        """Create invalid result"""
        result = {
            "winner": "invalid",
            "reason": reason,
            "status": "error",
            "game_valid": False
        }
        
        logger.warning(f"Invalid game: {reason}")
        return result