import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from learningAgents import ReinforcementAgent
from game import Directions

"""
How to Run:
    python pacman.py -p DeepQAgent -l smallGrid -x 1000 -n 1050
        -p DeepQAgent : uses this DQN implementation
        -l smallGrid : layout (smallGrid, mediumGrid)
        -x 1000      : number of training episodes
        -n 1050      : total episodes (train + test)
"""

# Set random seeds for reproducibility across Python, NumPy, and PyTorch
# this ensures same behavior across runs
SEED = 10
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True  # ensures deterministic CUDA operations
    torch.backends.cudnn.benchmark = False     # avoids nondeterministic kernel selection


# Q-Network: 2-layer CNN + 2-layer fully-connected head
class QNetwork(nn.Module):
    def __init__(self, input_channels, num_actions, height, width):
        super().__init__()

        # Convolutional feature extractor
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Dynamically compute fully-connected layer size
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, height, width)
            out = self.conv(dummy)
            flat_size = out.view(1, -1).size(1)

        # Fully connected Q-value predictor
        self.fc = nn.Sequential(
            nn.Linear(flat_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# Deep Q-Learning Agent
class DeepQAgent(ReinforcementAgent):
    def __init__(self,
                 input_channels=6,
                 num_actions=4,
                 epsilon=1.0,
                 epsilon_decay=0.9999,
                 epsilon_min=0.005,
                 gamma=0.95,
                 lr=0.001,
                 batch_size=128,
                 target_update_freq=2000,
                 replay_size=50_000,
                 **args):

        super().__init__(**args)

        # Hyperparameters
        self.input_channels = input_channels
        self.num_actions = num_actions
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.gamma = gamma
        self.lr = lr
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.step_count = 0

        # Device selection
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Map between integer actions and Pacman actions
        self.action_mapping = [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]
        self.action_indices = {a: i for i, a in enumerate(self.action_mapping)}

        # Networks will be created lazily once grid size is known
        self.online_net = None
        self.target_net = None
        self.net_initialized = False

        self.optimizer = None
        self.criterion = nn.MSELoss()

        # Experience replay buffer
        self.replay_buffer = deque(maxlen=replay_size)


    # Initialize networks once the grid size becomes known
    def _initialize_networks(self, height, width):
        self.online_net = QNetwork(self.input_channels, self.num_actions, height, width).to(self.device)
        self.target_net = QNetwork(self.input_channels, self.num_actions, height, width).to(self.device)

        # Sync target network
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        # Optimizer for online network
        self.optimizer = optim.Adam(self.online_net.parameters(), self.lr)
        self.net_initialized = True


    # Convert Pacman state to 6-channel binary tensor representation
    def getGridFromState(self, state):
        if state is None:
            return None

        walls = state.getWalls()
        food = state.getFood()

        W, H = walls.width, walls.height
        grid = np.zeros((6, H, W), dtype=np.float32)

        # Channel 0: walls
        for x in range(W):
            for y in range(H):
                if walls[x][y]:
                    grid[0, y, x] = 1.0

        # Channel 1: food
        for x in range(W):
            for y in range(H):
                if food[x][y]:
                    grid[1, y, x] = 1.0

        # Channel 2: Pacman
        px, py = state.getPacmanPosition()
        grid[2, int(py), int(px)] = 1.0

        # Channels 3 & 5: ghosts (normal & scared)
        for i in range(1, state.getNumAgents()):
            gx, gy = state.getGhostPosition(i)
            ghostState = state.getGhostState(i)
            isScared = ghostState.scaredTimer > 0

            if isScared:
                grid[5, int(gy), int(gx)] = 1.0
            else:
                grid[3, int(gy), int(gx)] = 1.0

        # Channel 4: capsules
        for cx, cy in state.getCapsules():
            grid[4, int(cy), int(cx)] = 1.0

        return grid


    # epsilon-greedy action selection with legal-action masking
    def getAction(self, state):
        legalActions = [a for a in self.getLegalActions(state) if a in self.action_mapping]
        if not legalActions:
            return Directions.STOP

        grid = self.getGridFromState(state)

        # Lazy network initialization based on grid shape
        if not self.net_initialized:
            H, W = grid.shape[1], grid.shape[2]
            self._initialize_networks(H, W)

        # Exploration step
        if random.random() < self.epsilon:
            action = random.choice(legalActions)
            self.doAction(state, action)
            return action

        # Exploitation step
        state_tensor = torch.tensor(grid, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_net(state_tensor).cpu().numpy()[0]

        # Mask illegal actions by assigning -inf
        masked = np.full_like(q_values, -np.inf)
        for a in legalActions:
            masked[self.action_indices[a]] = q_values[self.action_indices[a]]

        action = self.action_mapping[int(np.argmax(masked))]
        self.doAction(state, action)
        return action


    # Store transition, sample minibatch, perform Double-DQN update
    def update(self, state, action, nextState, reward):
        if action not in self.action_indices:
            return

        # Detect terminal states
        done = None
        if (nextState is None or nextState.isWin() or nextState.isLose()):
            done = 1
        else:
            done = 0

        # Small living penalty encourages progress
        if not done:
            reward -= 0.05

        s_grid = self.getGridFromState(state)
        ns_grid = self.getGridFromState(nextState) if nextState else np.zeros_like(s_grid)

        # Lazy init (state determines grid size)
        if not self.net_initialized:
            H, W = s_grid.shape[1], s_grid.shape[2]
            self._initialize_networks(H, W)

        # Save transition
        action_idx = self.action_indices[action]
        self.replay_buffer.append((s_grid, action_idx, reward, ns_grid, done))
        self.step_count += 1

        # Not enough samples yet
        if len(self.replay_buffer) < self.batch_size:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            return

        # Sample minibatch
        batch = random.sample(self.replay_buffer, self.batch_size)
        states_b, actions_b, rewards_b, nextstates_b, dones_b = zip(*batch)

        # Convert to tensors
        states_tensor = torch.tensor(np.stack(states_b), dtype=torch.float32, device=self.device)
        next_tensor   = torch.tensor(np.stack(nextstates_b), dtype=torch.float32, device=self.device)
        actions_tensor = torch.tensor(actions_b, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_tensor = torch.tensor(rewards_b, dtype=torch.float32, device=self.device).unsqueeze(1)
        dones_tensor = torch.tensor(dones_b, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q(s, a)
        q_values = self.online_net(states_tensor).gather(1, actions_tensor)

        # Double DQN target
        with torch.no_grad():
            next_online = self.online_net(next_tensor).argmax(dim=1, keepdim=True)
            next_target = self.target_net(next_tensor).gather(1, next_online)
            targets = rewards_tensor + (1 - dones_tensor) * self.gamma * next_target

        # Compute loss + update
        loss = self.criterion(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
        self.optimizer.step()

        # Periodically update target network
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        # Update epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
