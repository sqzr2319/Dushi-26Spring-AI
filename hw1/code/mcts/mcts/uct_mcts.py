from .node import MCTSNode, INF
from .config import MCTSConfig
from env.base_env import BaseGame
from other_algo.heuristic import go_heuristic_evaluation

import numpy as np

class UCTMCTSConfig(MCTSConfig):
    def __init__(
        self,
        n_rollout:int = 1,
        *args, **kwargs
    ):
        MCTSConfig.__init__(self, *args, **kwargs)
        self.n_rollout = n_rollout


class UCTMCTS:
    def __init__(self, init_env:BaseGame, config: UCTMCTSConfig, root:MCTSNode=None):
        self.config = config
        self.root = root
        if root is None:
            self.init_tree(init_env)
        self.root.cut_parent()
    
    def init_tree(self, init_env:BaseGame):
        # initialize the tree with the current state
        # fork the environment to avoid side effects
        env = init_env.fork()
        self.root = MCTSNode(
            action=None, env=env, reward=0,
        )
    
    def get_subtree(self, action:int):
        # return a subtree with root as the child of the current root
        # the subtree represents the state after taking action
        if self.root.has_child(action):
            new_root = self.root.get_child(action)
            return UCTMCTS(new_root.env, self.config, new_root)
        else:
            return None
    
    def uct_action_select(self, node:MCTSNode) -> int:
        # select the best action based on UCB when expanding the tree
        
        ########################
        # TODO: your code here #
        ########################
        valid_actions = np.where(node.action_mask == 1)[0]
        N_parent = np.sum(node.child_N_visit[valid_actions])
        
        best_actions = []
        best_ucb = -INF
        
        for a in valid_actions:
            N_child = node.child_N_visit[a]
            if N_child == 0:
                ucb = INF
            else:
                Q = node.child_V_total[a] / N_child
                ucb = Q + self.config.C * np.sqrt(np.log(N_parent) / N_child)
            
            if ucb > best_ucb:
                best_ucb = ucb
                best_actions = [a]
            elif ucb == best_ucb:
                best_actions.append(a)
                
        return np.random.choice(best_actions) if len(best_actions) > 0 else valid_actions[0]
        ########################

    def backup(self, node:MCTSNode, value:float) -> None:
        # backup the value of the leaf node to the root
        # update N_visit and V_total of each node in the path
        
        ########################
        # TODO: your code here #
        ########################
        curr = node
        while curr.parent is not None:
            curr.parent.child_N_visit[curr.action] += 1
            curr.parent.child_V_total[curr.action] += -value
            value = -value
            curr = curr.parent
        ########################    
            
    
    def rollout(self, node:MCTSNode) -> float:
        # simulate the game until the end
        # return the reward of the game
        # NOTE: the reward should be convert to the perspective of the current player!
        
        ########################
        # TODO: your code here #
        ########################
        env = node.env.fork()
        start_player = env.current_player
        r = 0
        actor = start_player
        
        while not env.ended:
            valid_actions = np.where(env.action_mask == 1)[0]
            action = np.random.choice(valid_actions)
            actor = env.current_player
            _, r, _ = env.step(action, return_obs=False)
            
        if actor == start_player:
            return float(r)
        else:
            return float(-r)
        ########################
    
    def pick_leaf(self) -> MCTSNode:
        # select the leaf node to expand
        # the leaf node is the node that has not been expanded
        # create and return a new node if game is not ended
        
        ########################
        # TODO: your code here #
        ########################
        curr = self.root
        while not curr.done:
            valid_actions = np.where(curr.action_mask == 1)[0]
            unexpanded = [a for a in valid_actions if not curr.has_child(a)]
            if len(unexpanded) > 0:
                action = np.random.choice(unexpanded)
                return curr.add_child(action)
            else:
                action = self.uct_action_select(curr)
                curr = curr.get_child(action)
        return curr
        ########################
    
    def get_policy(self, node:MCTSNode = None) -> np.ndarray:
        # return the policy of the tree(root) after the search
        # the policy conmes from the visit count of each action 
        
        ########################
        # TODO: your code here #
        ########################
        if node is None:
            node = self.root
            
        N = node.child_N_visit
        sum_N = np.sum(N)
        
        if sum_N == 0:
            policy = np.zeros_like(N, dtype=np.float32)
            valid = np.where(node.action_mask == 1)[0]
            policy[valid] = 1.0 / len(valid)
            return policy
            
        return N / sum_N
        ########################

    def search(self):
        # search the tree for n_search times
        # eachtime, pick a leaf node, rollout the game (if game is not ended) 
        #   for n_rollout times, and backup the value.
        # return the policy of the tree after the search
        for _ in range(self.config.n_search):
            leaf = self.pick_leaf()
            value = 0
            if leaf.done:
                ########################
                # TODO: your code here #
                ########################
                value = -leaf.reward
                ########################
            else:
                ########################
                # TODO: your code here #
                ########################
                for _ in range(self.config.n_rollout):
                    value += self.rollout(leaf)
                if self.config.n_rollout > 0:
                    value /= self.config.n_rollout
                # 引入该评估函数修正蒙特卡洛采样的评估结果
                heuristic_val = go_heuristic_evaluation(leaf.env)
                value = 0.5 * value + 0.5 * heuristic_val
                ########################
            self.backup(leaf, value)

        return self.get_policy(self.root)