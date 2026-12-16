use engine_combat::{AmmoType, CombatState, DamageType, WeaponCatalog, WeaponId};

#[test]
fn carry_round_trip_preserves_weapons_ammo_health_armor_and_resets_transient_state() {
    let mut source = CombatState::with_seed(WeaponCatalog::builtin(), 7);
    source.give_weapon(WeaponId::Pistol);
    source.give_ammo(AmmoType::Pistol, 42);
    source.give_weapon(WeaponId::Smg1);
    source.give_ammo(AmmoType::Smg1, 17);
    source.apply_player_damage(55.0, DamageType::Bullet);
    source.give_player_armor(35.0);
    source.apply_player_damage(20.0, DamageType::Bullet);
    let carry = source.export_carry();
    assert_eq!(carry.health, source.vitals().health);
    assert_eq!(carry.armor, source.vitals().armor);

    // Simulate a fresh map: new state with the full sandbox loadout.
    let mut dest = CombatState::with_loadout(WeaponCatalog::builtin());
    dest.set_god(true);
    dest.apply_carry(&carry);
    let snap = dest.snapshot();
    assert_eq!(snap.health, carry.health);
    assert_eq!(snap.armor, carry.armor);
    assert!(snap.alive);
    assert_eq!(snap.weapon, carry.active);
    assert_eq!(snap.owned, carry.owned);
    assert!(!snap.owned[WeaponId::Shotgun.index()]);
    assert!(!snap.owned[WeaponId::Crowbar.index()]);
    assert_eq!(
        dest.clip(WeaponId::Pistol),
        carry.clips[WeaponId::Pistol.index()]
    );
    assert_eq!(
        dest.reserve(AmmoType::Pistol),
        carry.ammo[AmmoType::Pistol.index()]
    );
    assert_eq!(
        dest.reserve(AmmoType::Smg1),
        carry.ammo[AmmoType::Smg1.index()]
    );
    assert_eq!(snap.god, carry.god);
    assert!(!snap.reloading && !snap.switching);

    // Dead state carries the respawn timer on arrival.
    let mut dead = CombatState::new(WeaponCatalog::builtin());
    dead.apply_player_damage(500.0, DamageType::Bullet);
    let dead_carry = dead.export_carry();
    let mut revived_slot = CombatState::with_loadout(WeaponCatalog::builtin());
    revived_slot.apply_carry(&dead_carry);
    assert!(!revived_slot.snapshot().alive);
    assert_eq!(revived_slot.snapshot().health, 0.0);
}
