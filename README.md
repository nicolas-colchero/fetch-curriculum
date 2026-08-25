# Using Curriculum Learning on the FetchPickAndPlace task

This project was made with the assistance of Claude code.

The project consists of using Curriculum Learning to improve the learning process of a SAC (Soft Actor Critic) model on the 'FetchPickAndPlace' task (of Gymnasium, [see task](https://robotics.farama.org/envs/fetch/pick_and_place/)).
In this task, the model controls a robotic arm and it must pick an object from one location and move it to another. An episoede ends after 50 timesteps.

## Curriculum Learning

Curriculum Learning is a technique in Reinforcement Learning used when rewards are sparse. In tasks in which models only receive rewards after a sucess or fail, if a random model is very likely to fail the model will not be able to learn since during most (early) executions it will see no difference on rewards (since it fails). One common solution to this problem is to include heuristic rewards to the model. Another solution is curriculum learning, in which several stages, with early stages restricting the difficulty of the problem in some way. The final stage consists of the unrestricted problem. The metric for passing from one stage to the next is ussually success rate on the current stage.

## Findings

- Curriculum Learning based on distance to the target showed to be uneffective, proving even worse than the target model (during training, the model rarely passed the first stage of curriculum learning).
- Providing early examples in which the obect starts already picked showed to be highly effective, allowing training to reach over 0.9 success rate.

## Methodology

First, a distance-based approach was attempted. The difficulty of a task was measured by how far the object had to be moved from its starting position. Thus, in each step of Curriculum Learning, scenarios would be generated until a scenario was generated in which the goal was closer to the goal than a certain threshold. Then, that episode would be used for training. Three stages were defined with threshold distances \[0.175,0.276,NULL\]. The condition to pass to the next stage of curriculum learning was to achieve over a 0.7 success rate in the previous 100 episodes.

This approach failed. During training, the model only reached the second stage in one out of five cases. Thus, it performed worse than the baseline model (SAC without Curriculum Training).

The following graph shows the succes rate of the last 20 episodes at each training timestep:

![](comparison_plot_old.png)

The reason why the curriculum approach performs worse than the baseline is completely understood by the fact that it got stuck in stage 1 (it only trained on scenarios where the goal was close to the starting position and perform bad in those scenarios as well).

The fact that training was getting stuck at the first curriculum stage was a strong evidence that the way the difficulty of the problem was being measured (by distance) was the wrong way. The difficult part of the problem is actually grabbing the object, not moving it a long distance. So a previous stage was added into curriculum learning in which the object starts already grabbed (actually, the instructions for grabbing the model are hard-coded and the model is given the episode after (the model is not trained on the grabbing process)).

The following graph shows the succes rate of the last 20 episodes at each training timestep after this fix was implemented:

![](comparison_plot.png)

As we can see, the current approach proved to be a useful one. The model correctly transitions between all stages of Curriculum Learning (on average, at episodes 1182 (trasnision to stage 1), 2673 (transition to stage 2) and 3287 (transition to stage 3)). Note that each episode consist of 50 timesteps. Once it stage 3 (at around 164.350 timesteps) the model quickly improves until reaching nearly 1.0 success rate.

All 5 models trained with curriculum learning reach over 0.9 success rate after 300.000 training steps (on average they do so after 205.000 training steps). Meanwhile, none of the baseline models reach this threshold (their success rate after 300.000 training steps is \[0.0, 0.0, 0.2, 0.35, 0.5\]).