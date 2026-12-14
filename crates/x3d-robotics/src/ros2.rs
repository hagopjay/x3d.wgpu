//! Optional ROS 2 subscriber built on `r2r` (`--features ros2-r2r`).
//!
//! Keep this adapter at the edge: the core model and renderer never import ROS
//! types, and the callback is reduced immediately to the crate's semantic
//! [`crate::JointState`]. The application render loop remains the owner of the
//! X3D scene and applies accepted snapshots on its own thread.

use std::{cell::RefCell, collections::VecDeque, fmt, rc::Rc, time::Duration};

use futures::{executor::LocalPool, stream::StreamExt, task::LocalSpawnExt};

use crate::{
    JointState,
    error::{BridgeError, Result},
};

const QUEUE_CAPACITY: usize = 32;

/// `r2r` JointState subscription. Call [`Self::spin_once`] from the host's ROS
/// pump, then feed the returned messages into [`crate::JointStateAdapter`].
pub struct R2rJointStateSource {
    node: r2r::Node,
    executor: LocalPool,
    queue: Rc<RefCell<VecDeque<JointState>>>,
    topic: String,
}

impl fmt::Debug for R2rJointStateSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("R2rJointStateSource")
            .field("topic", &self.topic)
            .field("queued", &self.queue.borrow().len())
            .finish_non_exhaustive()
    }
}

impl R2rJointStateSource {
    /// Create a ROS 2 node and a `sensor_msgs/msg/JointState` subscriber.
    ///
    /// Use a namespace such as `/`; QoS defaults to the `sensor_data` profile
    /// (best effort, keep-last) so visualization consumes fresh state rather than
    /// replaying a long backlog.
    pub fn new(node_name: &str, namespace: &str, topic: &str) -> Result<Self> {
        let context = r2r::Context::create().map_err(|error| BridgeError::RosTransport(error.to_string()))?;
        let mut node = r2r::Node::create(context, node_name, namespace)
            .map_err(|error| BridgeError::RosTransport(error.to_string()))?;
        let subscriber = node
            .subscribe::<r2r::sensor_msgs::msg::JointState>(topic, r2r::QosProfile::sensor_data())
            .map_err(|error| BridgeError::RosTransport(error.to_string()))?;

        let queue = Rc::new(RefCell::new(VecDeque::with_capacity(QUEUE_CAPACITY)));
        let output = Rc::clone(&queue);
        let task = subscriber.for_each(move |message| {
            let stamp_ns = i64::from(message.header.stamp.sec)
                .saturating_mul(1_000_000_000)
                .saturating_add(i64::from(message.header.stamp.nanosec));
            let semantic = JointState {
                stamp_ns,
                frame_id: message.header.frame_id,
                name: message.name,
                position: message.position,
                velocity: message.velocity,
                effort: message.effort,
            };
            let mut queue = output.borrow_mut();
            if queue.len() == QUEUE_CAPACITY {
                queue.pop_front();
            }
            queue.push_back(semantic);
            futures::future::ready(())
        });
        let mut executor = LocalPool::new();
        executor.spawner().spawn_local(task).map_err(|error| BridgeError::RosTransport(error.to_string()))?;

        Ok(Self { node, executor, queue, topic: topic.to_owned() })
    }

    /// Pump ROS once and return every queued sample (bounded to 32, oldest first).
    pub fn spin_once(&mut self, timeout: Duration) -> Vec<JointState> {
        self.node.spin_once(timeout);
        self.executor.run_until_stalled();
        self.queue.borrow_mut().drain(..).collect()
    }

    /// Pump ROS once and return only the newest sample, dropping intermediate
    /// updates when the renderer runs slower than the publisher.
    pub fn poll_latest(&mut self, timeout: Duration) -> Option<JointState> {
        self.spin_once(timeout).pop()
    }

    pub fn topic(&self) -> &str {
        &self.topic
    }
}
