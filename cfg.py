from rtmio import Problem
def make(mode="photon"):
    # TG119-style goals (Rx 50 Gy): target in [50,55]; Core V25 <= 10%; 3-cm ring V30 <= 15%; hot-spot cap M = 65
    return Problem(mode, 50, 55, [("c", 25, 0.10), ("r", 30, 0.15)], M=65)
