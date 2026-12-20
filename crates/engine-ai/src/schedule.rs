//! Rust const schedule/task tables and the schedule runtime state
//! (design D-A2 in `docs/PHASE2_AI_ANIM.md`: schedules are compile-checked
//! Rust tables, not a runtime text DSL).
//!
//! The interpreter lives in `lib.rs` because tasks read/write NPC motor state
//! and pathfinding; this module holds the data model and tables.

use crate::conditions::*;
use crate::types::NpcActivity;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScheduleId {
    IdleStand,
    AlertFace,
    ChaseEnemy,
    HoldFace,
    MeleeAttack1,
    ShootEnemy,
    Investigate,
    FollowPlayer,
    CombatReposition,
}

impl ScheduleId {
    pub fn name(self) -> &'static str {
        match self {
            Self::IdleStand => "SCHED_IDLE_STAND",
            Self::AlertFace => "SCHED_ALERT_FACE",
            Self::ChaseEnemy => "SCHED_CHASE_ENEMY",
            Self::HoldFace => "SCHED_COMBAT_FACE",
            Self::MeleeAttack1 => "SCHED_MELEE_ATTACK1",
            Self::ShootEnemy => "SCHED_RANGE_ATTACK1",
            Self::Investigate => "SCHED_INVESTIGATE",
            Self::FollowPlayer => "SCHED_FOLLOW",
            Self::CombatReposition => "SCHED_COMBAT_REPOSITION",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskId {
    SetActivity,
    SetFailSchedule,
    StopMoving,
    FaceEnemy,
    GetPathToEnemy,
    GetPathToLkp,
    RunPath,
    WalkPath,
    WaitForMovement,
    Wait,
    WaitPvs,
    WaitForEnemy,
    Idle,
    AnnounceAttack,
    MeleeAttack1,
    ShootEnemy,
    FollowPlayer,
    GetPathToTactical,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TaskParam {
    None,
    Float(f32),
    Schedule(ScheduleId),
    Activity(NpcActivity),
}

impl TaskParam {
    pub fn as_f32(self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_schedule(self) -> Option<ScheduleId> {
        match self {
            Self::Schedule(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_activity(self) -> Option<NpcActivity> {
        match self {
            Self::Activity(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaskDef {
    pub task: TaskId,
    pub param: TaskParam,
}

impl TaskDef {
    pub const fn new(task: TaskId, param: TaskParam) -> Self {
        Self { task, param }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScheduleDef {
    pub id: ScheduleId,
    pub name: &'static str,
    pub tasks: &'static [TaskDef],
    pub interrupts: CondBits,
}

const fn mask(ids: &[usize]) -> CondBits {
    let mut bits = CondBits::EMPTY;
    let mut i = 0;
    while i < ids.len() {
        bits = bits.union(CondBits::bit(ids[i]));
        i += 1;
    }
    bits
}

const fn t(task: TaskId, param: TaskParam) -> TaskDef {
    TaskDef::new(task, param)
}

const TASKS_IDLE: &[TaskDef] = &[
    t(TaskId::SetActivity, TaskParam::Activity(NpcActivity::Idle)),
    t(TaskId::Idle, TaskParam::None),
];

const TASKS_ALERT: &[TaskDef] = &[
    t(TaskId::StopMoving, TaskParam::None),
    t(TaskId::FaceEnemy, TaskParam::None),
    t(TaskId::WaitForEnemy, TaskParam::None),
];

const TASKS_CHASE: &[TaskDef] = &[
    t(TaskId::SetActivity, TaskParam::Activity(NpcActivity::Run)),
    t(
        TaskId::SetFailSchedule,
        TaskParam::Schedule(ScheduleId::AlertFace),
    ),
    t(TaskId::GetPathToEnemy, TaskParam::None),
    t(TaskId::RunPath, TaskParam::None),
    t(TaskId::FaceEnemy, TaskParam::None),
];

const TASKS_HOLD_FACE: &[TaskDef] = &[
    t(TaskId::StopMoving, TaskParam::None),
    t(TaskId::FaceEnemy, TaskParam::None),
    t(TaskId::Wait, TaskParam::Float(0.2)),
];

const TASKS_MELEE: &[TaskDef] = &[
    t(TaskId::StopMoving, TaskParam::None),
    t(TaskId::FaceEnemy, TaskParam::None),
    t(TaskId::AnnounceAttack, TaskParam::None),
    t(TaskId::MeleeAttack1, TaskParam::None),
    t(TaskId::Wait, TaskParam::Float(0.25)),
];

const TASKS_SHOOT: &[TaskDef] = &[
    t(TaskId::StopMoving, TaskParam::None),
    t(TaskId::FaceEnemy, TaskParam::None),
    t(TaskId::AnnounceAttack, TaskParam::None),
    t(TaskId::ShootEnemy, TaskParam::None),
    t(TaskId::Wait, TaskParam::Float(0.3)),
];

const TASKS_FOLLOW: &[TaskDef] = &[
    t(
        TaskId::SetFailSchedule,
        TaskParam::Schedule(ScheduleId::FollowPlayer),
    ),
    t(TaskId::FollowPlayer, TaskParam::None),
];

const TASKS_INVESTIGATE: &[TaskDef] = &[
    t(TaskId::StopMoving, TaskParam::None),
    t(TaskId::SetActivity, TaskParam::Activity(NpcActivity::Walk)),
    t(TaskId::GetPathToLkp, TaskParam::None),
    t(TaskId::WalkPath, TaskParam::None),
];

const TASKS_REPOSITION: &[TaskDef] = &[
    t(TaskId::SetActivity, TaskParam::Activity(NpcActivity::Run)),
    t(TaskId::GetPathToTactical, TaskParam::None),
    t(TaskId::RunPath, TaskParam::None),
    t(TaskId::FaceEnemy, TaskParam::None),
];

static SCHED_IDLE: ScheduleDef = ScheduleDef {
    id: ScheduleId::IdleStand,
    name: "SCHED_IDLE_STAND",
    tasks: TASKS_IDLE,
    interrupts: mask(&[
        COND_NEW_ENEMY,
        COND_HEARD_NOISE,
        COND_LIGHT_DAMAGE,
        COND_HEAVY_DAMAGE,
    ]),
};

static SCHED_ALERT: ScheduleDef = ScheduleDef {
    id: ScheduleId::AlertFace,
    name: "SCHED_ALERT_FACE",
    tasks: TASKS_ALERT,
    interrupts: CondBits::EMPTY,
};

static SCHED_CHASE: ScheduleDef = ScheduleDef {
    id: ScheduleId::ChaseEnemy,
    name: "SCHED_CHASE_ENEMY",
    tasks: TASKS_CHASE,
    interrupts: mask(&[
        COND_ENEMY_DEAD,
        COND_CAN_MELEE_ATTACK1,
        COND_CAN_SHOOT,
        COND_TACTICAL_MOVE,
    ]),
};

static SCHED_HOLD_FACE: ScheduleDef = ScheduleDef {
    id: ScheduleId::HoldFace,
    name: "SCHED_COMBAT_FACE",
    tasks: TASKS_HOLD_FACE,
    interrupts: mask(&[
        COND_ENEMY_DEAD,
        COND_CAN_MELEE_ATTACK1,
        COND_CAN_SHOOT,
        COND_LOST_ENEMY,
        COND_TACTICAL_MOVE,
    ]),
};

static SCHED_MELEE: ScheduleDef = ScheduleDef {
    id: ScheduleId::MeleeAttack1,
    name: "SCHED_MELEE_ATTACK1",
    tasks: TASKS_MELEE,
    interrupts: mask(&[COND_ENEMY_DEAD]),
};

static SCHED_SHOOT: ScheduleDef = ScheduleDef {
    id: ScheduleId::ShootEnemy,
    name: "SCHED_RANGE_ATTACK1",
    tasks: TASKS_SHOOT,
    interrupts: mask(&[COND_ENEMY_DEAD, COND_TACTICAL_MOVE]),
};

static SCHED_INVESTIGATE: ScheduleDef = ScheduleDef {
    id: ScheduleId::Investigate,
    name: "SCHED_INVESTIGATE",
    tasks: TASKS_INVESTIGATE,
    interrupts: mask(&[COND_NEW_ENEMY, COND_HEAVY_DAMAGE, COND_LIGHT_DAMAGE]),
};

static SCHED_FOLLOW: ScheduleDef = ScheduleDef {
    id: ScheduleId::FollowPlayer,
    name: "SCHED_FOLLOW",
    tasks: TASKS_FOLLOW,
    interrupts: mask(&[
        COND_NEW_ENEMY,
        COND_LIGHT_DAMAGE,
        COND_HEAVY_DAMAGE,
        COND_ENEMY_DEAD,
        COND_LOST_ENEMY,
    ]),
};

static SCHED_REPOSITION: ScheduleDef = ScheduleDef {
    id: ScheduleId::CombatReposition,
    name: "SCHED_COMBAT_REPOSITION",
    tasks: TASKS_REPOSITION,
    interrupts: mask(&[
        COND_ENEMY_DEAD,
        COND_NEW_ENEMY,
        COND_LIGHT_DAMAGE,
        COND_HEAVY_DAMAGE,
    ]),
};

pub fn schedule_def(id: ScheduleId) -> &'static ScheduleDef {
    match id {
        ScheduleId::IdleStand => &SCHED_IDLE,
        ScheduleId::AlertFace => &SCHED_ALERT,
        ScheduleId::ChaseEnemy => &SCHED_CHASE,
        ScheduleId::HoldFace => &SCHED_HOLD_FACE,
        ScheduleId::MeleeAttack1 => &SCHED_MELEE,
        ScheduleId::ShootEnemy => &SCHED_SHOOT,
        ScheduleId::Investigate => &SCHED_INVESTIGATE,
        ScheduleId::FollowPlayer => &SCHED_FOLLOW,
        ScheduleId::CombatReposition => &SCHED_REPOSITION,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    Running,
    Complete,
    Failed,
}

/// Per-NPC schedule interpreter state.
#[derive(Debug, Clone)]
pub struct ScheduleRuntime {
    pub schedule: Option<ScheduleId>,
    pub task_index: usize,
    pub task_started: bool,
    /// Per-task countdown (seconds) for Wait/melee windup tasks.
    pub task_timer: f32,
    /// Remaining shots in a burst (ShootEnemy).
    pub shots_left: u32,
    /// Fail schedule installed by `TASK_SET_FAIL_SCHEDULE`.
    pub fail_schedule: Option<ScheduleId>,
    /// Last status returned by the current task (debug/tests).
    pub last_status: TaskStatus,
    /// Timestamp when the current schedule started (debug/wedge checks).
    pub schedule_started_time: f32,
}

impl Default for ScheduleRuntime {
    fn default() -> Self {
        Self {
            schedule: None,
            task_index: 0,
            task_started: false,
            task_timer: 0.0,
            shots_left: 0,
            fail_schedule: None,
            last_status: TaskStatus::Running,
            schedule_started_time: 0.0,
        }
    }
}

impl ScheduleRuntime {
    pub fn start_schedule(&mut self, id: ScheduleId, time: f32) {
        self.schedule = Some(id);
        self.task_index = 0;
        self.task_started = false;
        self.task_timer = 0.0;
        self.shots_left = 0;
        self.fail_schedule = None;
        self.last_status = TaskStatus::Running;
        self.schedule_started_time = time;
    }

    pub fn clear(&mut self) {
        self.schedule = None;
        self.task_index = 0;
        self.task_started = false;
        self.task_timer = 0.0;
        self.shots_left = 0;
        self.fail_schedule = None;
    }

    /// Current task definition, if a schedule is active and not finished.
    pub fn current_task(&self) -> Option<TaskDef> {
        let schedule = self.schedule?;
        schedule_def(schedule).tasks.get(self.task_index).copied()
    }
}
